"""Batched env with a gymnasium-style step API, rewards, truncation and episode bookkeeping."""
from typing import List, Optional

import numpy as np

from . import native
from .rewards import CombatShaping, RewardConfig, relic_ids
from .seeds import run_seed


NG = 16   # global observation columns the rewards read (sts_rl.rewards)


def _resolve_start_bundles(start_bundles):
    """Validate start bundles and return raw simulator card ids (lists of ints).

    Each bundle is a non-empty sequence of exact English names from ``native.CARD_NAMES`` or raw card ids.
    """
    if start_bundles is None:
        return []
    if isinstance(start_bundles, (str, bytes)):
        raise ValueError("start_bundles must be a list of card-name lists")
    names = list(native.CARD_NAMES)
    out = []
    for bi, bundle in enumerate(start_bundles):
        if isinstance(bundle, (str, bytes)):
            raise ValueError(f"start_bundles[{bi}] must be a non-empty list of card names or raw ids")
        try:
            cards = list(bundle)
        except TypeError:
            raise ValueError(f"start_bundles[{bi}] must be a non-empty list of card names or raw ids")
        if not cards:
            raise ValueError(f"start_bundles[{bi}] is empty")
        ids = []
        for card in cards:
            if isinstance(card, str):
                try:
                    ids.append(names.index(card))
                except ValueError:
                    raise ValueError(f"start_bundles[{bi}]: unknown card {card!r} (exact names from native.CARD_NAMES)")
            elif isinstance(card, (int, np.integer)) and not isinstance(card, bool):
                cid = int(card)
                if not 1 <= cid < len(names):
                    raise ValueError(f"start_bundles[{bi}]: card id {cid} out of range")
                ids.append(cid)
            else:
                raise ValueError(f"start_bundles[{bi}]: expected a card name or raw id, got {card!r}")
        out.append(ids)
    return out


class StsVecEnv:
    """n runs stepped together in C++ (OpenMP); results do not depend on ``threads``.

    reset(seed) -> obs, info;  step(actions) -> obs, reward, terminated, truncated, info

    - obs: float32 [n, OBS_SIZE]; info["mask"]: uint8 [n, N_ACTIONS] (1 = valid). ``action_masks()`` returns it too.
    - A run that ends is reset at once: obs is then the new run's first observation, info["final_obs"][i] the last
      one of the ended run (use it to bootstrap the value of a truncated run).
    - terminated: game over (win or death). truncated: ``max_steps`` env steps without an end (0 = no limit; the core
      itself has none).
    - info["episodes"]: the runs that ended this step, as dicts (seed, won, floor, death, deck, card offers and picks,
      upgrades, relics, path, actions, "return", "length", ...). Pass ``stats`` / ``archive`` to collect them.
    - Seeds: slot i starts with run_seed(seed, i) and continues with +n per finished run, so every run is replayable
      from its "seed" and "actions". ``set_seed_pool(seeds)`` replaces that sequence for automatic resets with an
      explicit FIFO list (after the pool is exhausted the +n sequence resumes); the initial reset never uses the pool.
    - copy=True returns copies; copy=False returns the native buffers, which the next step overwrites.
    - start_share, start_max: training option, not the real game. That share of runs starts with one random rare and two
      random uncommons of the class in the deck, plus random class cards up to start_max in all (``start_cards`` in the run; the archive does not keep such runs).
    - thin_share: training option, not the real game. A further share of runs starts with two Strikes and two Defends
      removed (``start_thin`` in the run; the archive does not keep them either).
    - modifier_share: training option, not the real game. That share of runs gets ``modifier=1``: enemy attacks,
      max/current HP, block gain, healing and summons are scaled by 9/10 (a 10% easing). Sampled from the run seed;
      evaluation uses 0. The archive does not keep these runs either, so an eased win is never reported as a real win.
    - start_bundles, start_bundle_share: training option, not the real game. With probability ``start_bundle_share``
      one of the fixed bundles (card names from ``native.CARD_NAMES`` or raw ids) is chosen from the run seed with its
      own salt (independent of start_share / thin_share / modifier_share) and appended to the starting deck after any
      start_share extra cards. All chosen cards are recorded in ``start_cards``; evaluation uses share 0 (real deck).
    - characters: "ironclad" (default), one name for every slot, or a list of n names (any mix). A slot
      keeps its character across its resets; ``self.characters`` / the observation's class block say which.
    """

    def __init__(self, n: int = 64, ascension: int = 0, threads: Optional[int] = None, max_steps: int = 0,
                 reward: Optional[RewardConfig] = None, final_act: bool = True, record: bool = True,
                 stats=None, archive=None, copy: bool = True, characters="ironclad", start_share: float = 0.0,
                 start_max: int = 0, thin_share: float = 0.0, modifier_share: float = 0.0,
                 start_bundles=None, start_bundle_share: float = 0.0):
        if not 0 <= ascension <= 20:
            raise ValueError("ascension 0 to 20")
        if not record and (stats is not None or archive is not None):
            raise ValueError("stats / archive need record=True (finished runs are reported from the episode log)")
        try:
            start_bundle_share = float(start_bundle_share)
        except (TypeError, ValueError):
            raise ValueError("start_bundle_share must be a number in 0..1")
        if not 0.0 <= start_bundle_share <= 1.0:
            raise ValueError("start_bundle_share must be between 0 and 1")
        bundle_ids = _resolve_start_bundles(start_bundles)
        if start_bundle_share > 0.0 and not bundle_ids:
            raise ValueError("start_bundle_share > 0 needs at least one start bundle")
        import os
        self.n, self.ascension = n, ascension
        self.threads = threads or min(n, os.cpu_count() or 1)
        self.max_steps = max_steps
        self.reward_config = reward or RewardConfig()
        self.shaping = (CombatShaping(n, self.reward_config)
                        if (self.reward_config.cards or self.reward_config.noprog) else None)
        self.stats, self.archive, self.copy = stats, archive, copy
        chars = [characters] * n if isinstance(characters, (str, int, np.integer)) else list(characters)
        if len(chars) != n:
            raise ValueError("characters: one name, or one per env")
        self.native = native.VecEnv(n, ascension, self.threads, max_steps, final_act, record, list(chars), start_share, start_max,
                                    thin_share, modifier_share, bundle_ids, start_bundle_share)
        self.characters = [native.CHARACTERS[c] for c in self.native.character]
        self._ret = np.zeros(n, np.float64)
        self._len = np.zeros(n, np.int64)
        self.total_steps = 0
        self.total_episodes = 0

    # ---------------------------------------------------------------- core API
    def set_modifier_share(self, share: float):
        """Share of *new* runs whose enemies are scaled by 9/10 (training only; evaluation keeps this at 0).
        Runs already in progress keep the modifier they were sampled with."""
        self.native.set_modifier_share(float(share))

    def set_seed_pool(self, seeds):
        """Replace the FIFO pool of seeds that automatic resets draw from. The next ``reset``/``reset_seeds`` still
        uses exactly the seeds it is given; only later auto-resets consume the pool. When the pool is empty the
        usual per-slot sequence (seed_i, seed_i + n, ...) continues, so not setting a pool keeps old behavior."""
        self.native.set_seed_pool([int(s) for s in seeds])

    def seed_pool(self):
        """What is left of the seed pool (a list of ints)."""
        return [int(s) for s in self.native.seed_pool()]

    def seed_pool_size(self):
        """How many seeds are left in the pool (cheap: does not copy the list)."""
        return int(self.native.seed_pool_size())

    def next_seeds(self):
        """Per-slot seeds the automatic resets will fall back to once the pool is empty."""
        return [int(s) for s in self.native.next_seeds()]

    def set_next_seeds(self, seeds):
        """Restore the fallback sequence saved with ``next_seeds()`` (after a reset that used pool seeds)."""
        seeds = [int(s) for s in seeds]
        if len(seeds) != self.n:
            raise ValueError(f"need {self.n} next seeds, got {len(seeds)}")
        self.native.set_next_seeds(seeds)

    def seed_state(self):
        """The exact resume point of the seed schedule: the remaining pool and each slot's fallback next seed."""
        return {"next_seeds": self.next_seeds(), "pool": self.seed_pool()}

    def reset(self, seed: int = 0):
        self.native.reset([run_seed(seed, i) for i in range(self.n)])
        if self.shaping is not None:
            self.shaping.reset()
        self._ret[:] = 0
        self._len[:] = 0
        return self._out(self.native.obs), {"mask": self._out(self.native.mask)}

    def reset_seeds(self, seeds):
        """Reset slot i with exactly ``seeds[i]``. Unlike ``reset(seed)`` the seed table does not depend on ``n``:
        evaluation can chunk one fixed list and every checkpoint sees the same seeds (paired evaluation)."""
        seeds = [int(s) for s in seeds]
        if len(seeds) != self.n:
            raise ValueError(f"need {self.n} seeds, got {len(seeds)}")
        self.native.reset(seeds)
        if self.shaping is not None:
            self.shaping.reset()
        self._ret[:] = 0
        self._len[:] = 0
        return self._out(self.native.obs), {"mask": self._out(self.native.mask)}

    def step(self, actions):
        v = self.native
        actions = np.asarray(actions, dtype=np.int32)
        bad = ~v.mask[np.arange(self.n), actions].astype(bool)
        if bad.any():   # checked before stepping, so a caught error leaves every slot and its return unchanged
            raise ValueError(f"{int(bad.sum())} actions were not valid (slots {np.flatnonzero(bad)[:8].tolist()})")
        need_relics = bool(self.reward_config.relic or self.reward_config.boss_relic)
        ctx = self.shaping.before(v.obs, actions) if self.shaping is not None else None
        before = v.obs[:, :NG].copy()
        before_relics = relic_ids(v.obs) if need_relics else None
        v.step(actions)
        term, trunc, won = v.terminated.astype(bool), v.truncated.astype(bool), v.won.astype(bool)
        ended = term | trunc
        after = v.obs[:, :NG].copy()
        after_relics = relic_ids(v.obs) if need_relics else None
        if ended.any():
            after[ended] = v.final_obs[ended, :NG]
            if need_relics:
                after_relics[ended] = relic_ids(v.final_obs[ended])
        deck_terms = bool(self.reward_config.deck_strike or self.reward_config.deck_strike_up
                          or self.reward_config.deck_defend or self.reward_config.deck_defend_up
                          or self.reward_config.deck_upgraded)
        reward = self.reward_config.compute(before, after, won, term & ~won, actions == native.ACT_END_TURN,
                                            before_relics=before_relics, after_relics=after_relics,
                                            final_obs=v.final_obs if deck_terms else None)
        if self.shaping is not None:
            reward = reward + self.shaping.after(v.obs, v.final_obs, actions, ended, ctx).astype(np.float32)
        self._ret += reward
        self._len += 1
        self.total_steps += self.n
        episodes: List[dict] = []
        if ended.any():
            episodes = v.pop_episodes()
            for ep in episodes:
                i = ep["slot"]
                ep["return"] = float(self._ret[i])
                ep["length"] = int(self._len[i])
                self._ret[i] = 0
                self._len[i] = 0
                if self.stats is not None:
                    self.stats.add(ep)
                # Not a real game: extra/thin starter deck or an eased (modifier) run. Keep it out of the archive so a
                # win under easing can never be reported as a real win; the episode dict still has its summary.
                if (self.archive is not None and "start_cards" not in ep and "start_thin" not in ep
                        and int(ep.get("modifier", 0)) == 0):
                    self.archive.add(ep)
            self.total_episodes += len(episodes)
        info = {"mask": self._out(v.mask), "final_obs": self._out(v.final_obs), "episodes": episodes}
        return self._out(v.obs), reward, term, trunc, info

    def action_masks(self) -> np.ndarray:
        return self._out(self.native.mask)

    def fork(self, src, dst):
        """Tree rollouts: slot dst[k] becomes a copy of slot src[k] (same run: seed, RNG state, actions so far), so the
        runs differ only in what is played after the fork. The overwritten runs are dropped, not reported; their slots
        keep their own seed sequences for the next reset."""
        self.native.fork([int(s) for s in src], [int(d) for d in dst])
        if self.shaping is not None:
            self.shaping.fork([int(s) for s in src], [int(d) for d in dst])

    # ---------------------------------------------------------------- inspection
    def episode(self, i: int) -> dict:
        """Slot i's run so far (same fields as a finished run)."""
        return self.native.episode(i)

    def env(self, i: int):
        """A copy of slot i as a native Env (clone, step and inspect it freely)."""
        return self.native.env(i)

    def render(self, i: int = 0) -> str:
        from .obs import render
        return render(self.native.obs[i], self.native.mask[i])

    def _out(self, a):
        return a.copy() if self.copy else a


def random_actions(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One uniformly random valid action per row (a baseline policy)."""
    return (rng.random(mask.shape) * mask).argmax(axis=1).astype(np.int32)
