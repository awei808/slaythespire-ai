"""Rewards from observation deltas. The trainer owns the weights; these are only starting points.

Reward for a step = sum of the enabled terms between the observation before and after it (after = final_obs when the
run ended). The scalar terms read player-visible numbers from the global block; the relic term reads the relic block.

Act 4: beating the act 3 boss pays ``win`` whether the run ends there (no keys) or goes on to act 4 (all three keys),
so taking the keys never costs the act 3 reward. Entering act 4 also pays ``act4``; beating the Heart pays ``heart``
(in place of a second ``win``). ``key`` is paid per key picked up (ruby, emerald, sapphire).

``combat`` is paid for every fight won, whatever the room; ``elite`` / ``boss`` are optional extra bonuses on top of it.
``relic`` / ``boss_relic`` pay for every relic newly present in the relic block (any source: combat, elite, boss, event,
chest); a boss-tier relic uses ``boss_relic`` (tier from ``native.RELIC_FACTS``), the rest use ``relic``. The relic term
needs full observations or explicit relic-id arrays; ``StsVecEnv`` passes the latter only when a relic weight is set.

``hp_by_act`` / ``floor_by_act`` replace ``hp`` / ``floor`` with four weights, one per act: the same step pays more
(or less) late in the run. ``heal_scale`` scales only the healing side of ``hp`` / ``hp_by_act`` (a positive hp
change); damage keeps its full weight. ``turn`` is paid on each end-turn action (the action, not a clock):
``turn = 20 * step`` is "one turn costs twenty steps". ``human_hp`` compares the agent's hp/max_hp at each completed
floor with a human reference table (``human_hp_by_floor``): positive when healthier than the human line, negative when
below it.

``cards`` pays per card played in battle, up to ``cards_turn_cap`` a turn and ``cards_fight_cap`` a fight;
``cards_need_progress`` pays only the plays that changed something themselves (damage, debuff, power, energy, useful
block). ``noprog`` is paid per no-progress turn after ``noprog_after`` consecutive ones, capped per fight at
``noprog_fight_cap`` (0 = no cap). Both need full observations and are computed by ``CombatShaping``; ``StsVecEnv``
owns its per-slot state and calls it around ``native.step``.

``deck_strike`` / ``deck_strike_up`` / ``deck_defend`` / ``deck_defend_up`` / ``deck_upgraded`` are paid once when a
run ends (won or lost; truncation does not end the game) from the final master deck in a full final observation.  A
Strike uses its non-upgraded or upgraded weight; a Defend likewise; every upgraded card also adds ``deck_upgraded``
(so an upgraded Strike/Defend receives its tier weight plus the universal upgrade term).  The deck block is capped at
96 cards, the maximum the observation exposes.
"""
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np

from . import native

G_HP, G_MAX_HP, G_GOLD, G_FLOOR, G_ACT = 0, 1, 2, 3, 4
G_IN_BATTLE, G_ROOM = 7, 8   # G_ROOM = Room + 1 (sim/include/constants/Rooms.h: ELITE 3, BOSS 6)
ROOM_ELITE, ROOM_BOSS = 3 + 1, 6 + 1
G_KEYS = slice(12, 15)   # red, green, blue key flags

_RELIC_OFF, _RELIC_ROWS, _RELIC_WIDTH = native.OBS_LAYOUT["relics"]
_RELIC_IDS = len(native.RELIC_NAMES) + 1          # observation ids are enum value + 1
_BOSS_RELIC = np.zeros(_RELIC_IDS, bool)
_BOSS_RELIC[[i + 1 for i, row in enumerate(native.RELIC_FACTS) if row[3] > 0]] = True

# Combat shaping (per-turn card plays and the no-progress penalty) reads these blocks. The monster row is
# (id, hp, max hp, block, dead, half dead, targetable, intent, shown damage, hits, statuses...); a debuff amount
# going up means the player did something useful. The card fact at index 5 is "this card is a power".
_PL_OFF = native.OBS_LAYOUT["player"][0]
_MO_OFF, _MO_ROWS, _MO_W = native.OBS_LAYOUT["monsters"]
_HA_OFF, _, _HA_W = native.OBS_LAYOUT["hand"]
_DECK_OFF, _DECK_ROWS, _DECK_W = native.OBS_LAYOUT["deck"]
_STRIKE_IDS = frozenset(i for i, n in enumerate(native.CARD_IDS) if str(n).startswith("Strike_"))
_DEFEND_IDS = frozenset(i for i, n in enumerate(native.CARD_IDS) if str(n).startswith("Defend_"))
_MO_HP, _MO_BLOCK, _MO_DMG, _MO_HITS = 1, 3, 8, 9
_MON_STATUS = list(native.MONSTER_STATUS_NAMES)
_MON_STATUS_BASE = native.MONSTER_BASE
_DEBUFF_COLS = [_MON_STATUS_BASE + _MON_STATUS.index(k) for k in ("POISON", "VULNERABLE", "WEAK")]
_CARD_FACTS = np.asarray(native.CARD_FACTS)
_POWER_FACT = 5


def relic_ids(obs) -> np.ndarray:
    """Relic ids in a full observation [OBS_SIZE] or a batch [n, OBS_SIZE]; 0 = an empty slot."""
    a = np.asarray(obs)
    block = a[..., _RELIC_OFF:_RELIC_OFF + _RELIC_ROWS * _RELIC_WIDTH]
    if a.ndim == 1:
        return block.reshape(_RELIC_ROWS, _RELIC_WIDTH)[:, 0].copy()
    return block.reshape(a.shape[0], _RELIC_ROWS, _RELIC_WIDTH)[:, :, 0].copy()


@dataclass
class RewardConfig:
    win: float = 1.0           # the act 3 boss is beaten (the run is won, or it goes on to act 4)
    act4: float = 0.0          # act 4 is entered (all three keys), on top of win
    heart: float = 1.0         # the Heart is beaten (the act 4 win)
    key: float = 0.0           # per key picked up
    loss: float = 0.0          # the player died
    floor: float = 0.01        # per floor climbed (55 floors to the Heart)
    act: float = 0.0           # per act finished (counted when the act number goes up)
    combat: float = 0.0        # per fight won, any room (elite/boss add their own extra if set; event fights included)
    elite: float = 0.0         # extra per elite fight won (legacy; the relic config leaves this at zero)
    boss: float = 0.0          # extra per boss fight won (legacy; the act reward comes later, when the act goes up)
    relic: float = 0.0         # per new non-boss relic acquired (combat, elite, boss, event, chest)
    boss_relic: float = 0.0    # per new boss-tier relic acquired
    human_hp: float = 0.0      # weight on (agent hp/max_hp - human reference) when a floor is completed
    human_hp_by_floor: Optional[tuple] = None   # human reference hp/max_hp for floors 1..N
    hp: float = 0.0            # per point of hp change, as a fraction of max hp (negative when hurt)
    hp_by_act: Optional[tuple] = None   # four weights (act 1..4) replacing hp when set: e.g. (0.2, 0.1, 0.05, 0)
    heal_scale: float = 1.0    # healing (a positive hp change) counts this much in hp/hp_by_act; damage stays 1.0
    hp_battle_scale: float = 1.0  # multiplier on hp/hp_by_act when the step starts in battle
    hp_idle_scale: float = 1.0    # multiplier on hp/hp_by_act outside battle (campfire, events, map)
    max_hp: float = 0.0        # per point of max hp change
    gold: float = 0.0          # per point of gold change
    gold_earned: float = 0.0   # per point of gold gained: holding it pays nothing, spending or losing it costs nothing
    step: float = 0.0          # per env step (negative = time pressure)
    turn: float = 0.0          # per turn ended (the end-turn action; 20 * step = "one turn costs twenty steps")
    floor_by_act: Optional[tuple] = None   # four weights (act 1..4) replacing floor when set: e.g. (0.1, 0.15, 0.2, 0.25)
    cards: float = 0.0         # per card played in battle (see CombatShaping)
    cards_turn_cap: int = 10   # at most this many paid cards a turn
    cards_fight_cap: int = 50  # at most this many paid cards a fight
    cards_need_progress: bool = True   # a card pays only when its own play changed something (damage, block, ...)
    noprog_after: int = 3      # consecutive no-progress turns before the penalty starts
    noprog: float = 0.0        # per no-progress turn after that (negative = penalty)
    noprog_fight_cap: float = 0.0   # per-fight floor on the accumulated penalty (0 = no cap; negative = cap)
    deck_strike: float = 0.0   # terminal: per non-upgraded Strike in the final deck
    deck_strike_up: float = 0.0  # terminal: per upgraded Strike in the final deck
    deck_defend: float = 0.0   # terminal: per non-upgraded Defend in the final deck
    deck_defend_up: float = 0.0  # terminal: per upgraded Defend in the final deck
    deck_upgraded: float = 0.0  # terminal: per upgraded card in the final deck (Strike/Defend included)

    def to_dict(self) -> dict:
        return asdict(self)

    def compute(self, before: np.ndarray, after: np.ndarray, won: np.ndarray, lost: np.ndarray,
                end_turn: Optional[np.ndarray] = None, before_relics: Optional[np.ndarray] = None,
                after_relics: Optional[np.ndarray] = None,
                final_obs: Optional[np.ndarray] = None) -> np.ndarray:
        """before / after: [n, OBS_SIZE] observations; won / lost: [n] bools; end_turn: [n] bools (the action was
        end turn). before_relics / after_relics: optional [n, R] relic-id arrays; when omitted and the observations are
        full, they are read from the relic block. final_obs: optional full observations of the ended runs (shape
        [n, OBS_SIZE]), required for the terminal deck terms. Returns float32 [n]."""
        b, a = before[:, :16].astype(np.float64), after[:, :16].astype(np.float64)
        r = np.zeros(len(before))
        ai = np.clip(a[:, G_ACT].astype(np.int64), 1, 4) - 1 if (self.hp_by_act is not None
                                                                  or self.floor_by_act is not None) else None
        if self.floor or self.floor_by_act is not None:
            w = self.floor if self.floor_by_act is None else np.asarray(self.floor_by_act, np.float64)[ai]
            r += w * np.maximum(a[:, G_FLOOR] - b[:, G_FLOOR], 0)
        if self.human_hp and self.human_hp_by_floor is not None:
            climbed = (a[:, G_FLOOR] - b[:, G_FLOOR]) > 0
            idx = np.clip(a[:, G_FLOOR].astype(np.int64) - 1, 0, len(self.human_hp_by_floor) - 1)
            ref = np.asarray(self.human_hp_by_floor, np.float64)[idx]
            frac = a[:, G_HP] / np.maximum(a[:, G_MAX_HP], 1)
            r += self.human_hp * climbed * (frac - ref)
        if self.combat or self.elite or self.boss:
            won_fight = (b[:, G_IN_BATTLE] > 0) & (a[:, G_IN_BATTLE] == 0) & ~lost & (a[:, G_HP] > 0)
            room = b[:, G_ROOM]
            r += won_fight * (self.combat
                              + np.where(room == ROOM_ELITE, self.elite, 0.0)
                              + np.where(room == ROOM_BOSS, self.boss, 0.0))
        if self.relic or self.boss_relic:
            if before_relics is None and before.shape[1] >= native.OBS_SIZE:
                before_relics, after_relics = relic_ids(before), relic_ids(after)
            if before_relics is not None and after_relics is not None:
                n = len(before)
                b_ids = np.asarray(before_relics, np.int64).reshape(n, -1)
                a_ids = np.asarray(after_relics, np.int64).reshape(n, -1)
                rows = np.arange(n)[:, None]
                had = np.zeros((n, _RELIC_IDS), bool)
                has = np.zeros_like(had)
                had[rows, b_ids] = b_ids > 0
                has[rows, a_ids] = a_ids > 0
                new = has & ~had
                bosses = new[:, _BOSS_RELIC].sum(axis=1)
                r += self.relic * (new.sum(axis=1) - bosses) + self.boss_relic * bosses
        if self.act:
            r += self.act * np.maximum(a[:, G_ACT] - b[:, G_ACT], 0)
        if self.hp or self.hp_by_act is not None:
            w = self.hp if self.hp_by_act is None else np.asarray(self.hp_by_act, np.float64)[ai]
            delta = a[:, G_HP] - b[:, G_HP]
            if self.heal_scale != 1.0:
                delta = np.where(delta > 0, delta * self.heal_scale, delta)
            if self.hp_battle_scale != 1.0 or self.hp_idle_scale != 1.0:
                scale = np.where(b[:, G_IN_BATTLE] > 0, self.hp_battle_scale, self.hp_idle_scale)
                delta = delta * scale
            r += w * delta / np.maximum(b[:, G_MAX_HP], 1)
        if self.max_hp:
            r += self.max_hp * (a[:, G_MAX_HP] - b[:, G_MAX_HP])
        if self.gold:
            r += self.gold * (a[:, G_GOLD] - b[:, G_GOLD])
        if self.gold_earned:
            r += self.gold_earned * np.maximum(a[:, G_GOLD] - b[:, G_GOLD], 0)
        if self.key:
            r += self.key * np.maximum(a[:, G_KEYS] - b[:, G_KEYS], 0).sum(axis=1)
        to_act4 = (b[:, G_ACT] == 3) & (a[:, G_ACT] == 4)
        heart = won & (a[:, G_ACT] == 4)
        r += self.step
        if self.turn and end_turn is not None:
            r += self.turn * np.asarray(end_turn, dtype=np.float64)
        r += self.win * ((won & ~heart) | to_act4) + self.act4 * to_act4 + self.heart * heart + self.loss * lost
        if final_obs is not None and (self.deck_strike or self.deck_strike_up or self.deck_defend
                                      or self.deck_defend_up or self.deck_upgraded):
            ended = (won | lost)
            if ended.any():
                deck = final_obs[ended, _DECK_OFF:_DECK_OFF + _DECK_ROWS * _DECK_W].reshape(-1, _DECK_ROWS, _DECK_W)
                valid = deck[:, :, 0] > 0
                ids = np.rint(deck[:, :, 0]).astype(np.int64) - 1
                up = deck[:, :, 1] > 0.5
                strike = valid & np.isin(ids, list(_STRIKE_IDS))
                defend = valid & np.isin(ids, list(_DEFEND_IDS))
                w = np.zeros(deck.shape[:2], np.float64)
                w += np.where(strike & ~up, self.deck_strike, 0.0)
                w += np.where(strike & up, self.deck_strike_up, 0.0)
                w += np.where(defend & ~up, self.deck_defend, 0.0)
                w += np.where(defend & up, self.deck_defend_up, 0.0)
                w += np.where(valid & up, self.deck_upgraded, 0.0)
                r[ended] += w.sum(axis=1)
        return r.astype(np.float32)


class CombatShaping:
    """Per-turn card-play reward and no-progress penalty, in battle only.

    The state is per env slot: the paid cards of the turn and the fight, the turn's progress flags, and the
    consecutive no-progress count. ``StsVecEnv`` calls ``before`` (observation, actions) before stepping, then
    ``after`` (new observation, the ended slots' final observation, actions, ended, before) after it; ``fork`` copies
    the state with the env and ``reset`` clears it. A run that ends and resets also clears the slot.

    A play pays when it changed something itself: enemy hp down, enemy poison/vulnerable/weak up, a power, energy up,
    the player healed, or block gained while an enemy shows an attack. A turn makes progress under the same list, plus
    a potion. Draw alone is not progress: a loop that only cycles cards must not farm the reward or dodge the penalty.
    """

    def __init__(self, n: int, cfg: RewardConfig):
        self.n, self.cfg = n, cfg
        self.active = bool(cfg.cards or cfg.noprog)
        self.reset()

    def reset(self):
        n = self.n
        self.in_fight = np.zeros(n, bool)
        self.turn = np.zeros(n, np.int32)
        self.plays = np.zeros(n, np.int32)
        self.turn_heal = np.zeros(n, bool)
        self.turn_power = np.zeros(n, bool)
        self.turn_potion = np.zeros(n, bool)
        self.turn_damage = np.zeros(n, bool)
        self.turn_debuff = np.zeros(n, bool)
        self.turn_attacking = np.zeros(n, bool)
        self.block0 = np.zeros(n, np.float64)
        self.block_max = np.zeros(n, np.float64)
        self.energy0 = np.zeros(n, np.float64)
        self.energy_max = np.zeros(n, np.float64)
        self.fight_cards = np.zeros(n, np.int32)
        self.fight_np = np.zeros(n, np.float64)
        self.np_len = np.zeros(n, np.int32)

    def _arrays(self):
        return (self.in_fight, self.turn, self.plays, self.turn_heal, self.turn_power, self.turn_potion,
                self.turn_damage, self.turn_debuff, self.turn_attacking, self.block0, self.block_max,
                self.energy0, self.energy_max, self.fight_cards, self.fight_np, self.np_len)

    def fork(self, src, dst):
        for a in self._arrays():
            a[dst] = a[src]

    @staticmethod
    def _summaries(obs):
        """(battle, enemy hp, enemy block, debuff total, block, energy, turn, attacking, player hp)."""
        n = obs.shape[0]
        mon = obs[:, _MO_OFF:_MO_OFF + _MO_ROWS * _MO_W].reshape(n, _MO_ROWS, _MO_W)
        return (obs[:, G_IN_BATTLE] > 0,
                np.maximum(mon[:, :, _MO_HP], 0).sum(axis=1),
                np.maximum(mon[:, :, _MO_BLOCK], 0).sum(axis=1),
                mon[:, :, _DEBUFF_COLS].sum(axis=(1, 2)),
                obs[:, _PL_OFF + 2].copy(), obs[:, _PL_OFF + 3].copy(), obs[:, _PL_OFF + 4].astype(np.int32),
                ((mon[:, :, _MO_DMG] > 0) | (mon[:, :, _MO_HITS] > 0)).any(axis=1), obs[:, G_HP].copy())

    def before(self, obs, actions):
        """The per-slot context of the decision step (call before native.step)."""
        battle, ehp, eblock, debuff, block, energy, turn, attacking, hp = self._summaries(obs)
        play = battle & (actions < 50)
        row = np.where(play, actions // 5, 0)
        idx = np.arange(len(actions))
        off = _HA_OFF + row * _HA_W
        # Observation card ids are raw enum ids + 1; CARD_FACTS is indexed by the raw id.
        card = np.clip(obs[idx, off].astype(np.int64) - 1, 0, _CARD_FACTS.shape[1] - 1)
        up = np.clip(obs[idx, off + 1].astype(np.int64), 0, 1)
        power = play & (_CARD_FACTS[up, card, _POWER_FACT] > 0)
        potion = battle & (actions >= 50) & (actions < 75)
        return dict(battle=battle, ehp=ehp, eblock=eblock, debuff=debuff, block=block, energy=energy, turn=turn,
                    attacking=attacking, hp=hp, power=power, potion=potion)

    def _set_turn(self, mask, turn, block, energy, attacking):
        self.turn[mask] = turn[mask]
        self.plays[mask] = 0
        self.turn_heal[mask] = False
        self.turn_power[mask] = False
        self.turn_potion[mask] = False
        self.turn_damage[mask] = False
        self.turn_debuff[mask] = False
        self.turn_attacking[mask] = attacking[mask]
        self.block0[mask] = block[mask]
        self.block_max[mask] = block[mask]
        self.energy0[mask] = energy[mask]
        self.energy_max[mask] = energy[mask]

    def _clear_turn(self, mask):
        self.plays[mask] = 0
        self.turn_heal[mask] = False
        self.turn_power[mask] = False
        self.turn_potion[mask] = False
        self.turn_damage[mask] = False
        self.turn_debuff[mask] = False
        self.turn_attacking[mask] = False
        self.block0[mask] = 0
        self.block_max[mask] = 0
        self.energy0[mask] = 0
        self.energy_max[mask] = 0

    def _clear_fight(self, mask):
        self.in_fight[mask] = False
        self.fight_cards[mask] = 0
        self.fight_np[mask] = 0
        self.np_len[mask] = 0
        self._clear_turn(mask)

    def after(self, obs, final_obs, actions, ended, ctx):
        """The shaping reward of the step; obs is the new state, final_obs the last state of the ended slots."""
        cfg = self.cfg
        n = self.n
        r = np.zeros(n, np.float64)
        if not self.active:
            return r
        battle_a, ehp_a, eblock_a, deb_a, block_a, energy_a, turn_a, atk_a, hp_a = self._summaries(obs)
        if ended.any():
            i = np.flatnonzero(ended)
            (battle_a[i], ehp_a[i], eblock_a[i], deb_a[i], block_a[i], energy_a[i], turn_a[i], atk_a[i],
             hp_a[i]) = self._summaries(final_obs[i])
        battle_b = ctx["battle"]
        idle = ~battle_b
        if idle.any():
            self._clear_fight(idle)
        start = battle_b & ~self.in_fight
        if start.any():
            self.in_fight[start] = True
            self.fight_cards[start] = 0
            self.fight_np[start] = 0
            self.np_len[start] = 0
            self._set_turn(start, ctx["turn"], ctx["block"], ctx["energy"], ctx["attacking"])
        ib = battle_b
        if ib.any():
            self.turn_damage[ib] |= ehp_a[ib] < ctx["ehp"][ib]
            self.turn_debuff[ib] |= deb_a[ib] > ctx["debuff"][ib]
            self.turn_attacking[ib] |= ctx["attacking"][ib]
            self.turn_heal[ib] |= hp_a[ib] > ctx["hp"][ib]
            self.block_max[ib] = np.maximum(self.block_max[ib], np.maximum(ctx["block"][ib], block_a[ib]))
            self.energy_max[ib] = np.maximum(self.energy_max[ib], np.maximum(ctx["energy"][ib], energy_a[ib]))
            self.turn_power[ib] |= ctx["power"][ib]
            self.turn_potion[ib] |= ctx["potion"][ib]
        play = battle_b & (actions < 50)
        if play.any():
            self.turn_damage[play] |= eblock_a[play] < ctx["eblock"][play]   # chipping block is progress
            if cfg.cards:
                effective = ((ehp_a < ctx["ehp"]) | (eblock_a < ctx["eblock"]) | (deb_a > ctx["debuff"])
                             | (hp_a > ctx["hp"]) | ctx["power"] | (energy_a > ctx["energy"])
                             | ((block_a > ctx["block"]) & ctx["attacking"]))
                ok = play & (effective if cfg.cards_need_progress else True)
                pay = ok & (self.plays < cfg.cards_turn_cap) & (self.fight_cards < cfg.cards_fight_cap)
                r += np.where(pay, cfg.cards, 0.0)
                self.plays += pay.astype(np.int32)
                self.fight_cards += pay.astype(np.int32)
        finalize = battle_b & ((actions == native.ACT_END_TURN) | (~battle_a) | (ctx["turn"] != self.turn) | ended)
        if finalize.any():
            progress = (self.turn_damage | self.turn_debuff | self.turn_power | self.turn_potion | self.turn_heal
                        | (self.energy_max > self.energy0)
                        | ((self.block_max > self.block0) & self.turn_attacking))
            self.np_len[finalize] = np.where(progress[finalize], 0, self.np_len[finalize] + 1)
            if cfg.noprog < 0:
                hit = finalize & (self.np_len >= max(cfg.noprog_after, 1))
                if hit.any():
                    pen = np.full(n, cfg.noprog, np.float64)
                    if cfg.noprog_fight_cap < 0:
                        pen = np.maximum(pen, cfg.noprog_fight_cap - self.fight_np)
                    pen = np.where(hit, pen, 0.0)
                    r += pen
                    self.fight_np += pen
            self._clear_turn(finalize)
            cont = finalize & battle_a & ~ended
            if cont.any():
                self._set_turn(cont, turn_a, block_a, energy_a, atk_a)
            over = finalize & (~battle_a | ended)
            if over.any():
                self._clear_fight(over)
        return r
