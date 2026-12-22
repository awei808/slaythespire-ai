"""Out-of-combat action rules: campfire upgrades and a human card-pick prior.

The full-run policy learned to rest at every campfire and to pick cards close to random (PROGRESS 1.18).  These rules
constrain those screens during rollouts and evaluation.  They change the action mask before the policy samples, so PPO
still optimises a valid distribution over the remaining actions (nothing is overridden after sampling).

- campfire: on a REST screen, when hp / max_hp >= ``hp_threshold`` and SMITH is valid, REST is masked.  Other options
  (RECALL, LIFT, TOKE, DIG) stay available.
- card reward: on a REWARDS screen with exactly three card choices, the human BC CardNet (``runs/human_bc_final/card.pt``)
  scores the three cards plus skip.  Only its top choice (top two with ``top=2``) stays selectable.  Potions, relics,
  gold and skip are left alone; when BC prefers skip, the three cards are masked.

Both rules are off unless ``train.py`` / ``play.py`` are given ``--ooc``.

``SoftBCPrior`` is the non-masking counterpart used by ``train.py --bc-prior``: its log-probabilities over the card and
campfire choices are added to the policy logits with a small weight, so the human choice is a prior that PPO can move
away from, not a hard constraint. Route choices have no live action mapping (a room type is not a map node) and stay
out of the soft prior.
"""
import re

import numpy as np
import torch
from torch import nn

from sts_rl import N_ACTIONS, native
from sts_rl.obs import N

from human_bc import CardNet
from human_fights import RELIC_ALIASES as _RELIC_INTERNAL_ALIASES

ACT_CHOOSE = 81
L = native.OBS_LAYOUT
G_OFF, _, G_W = L["global"]
DECK_OFF, DECK_ROWS, DECK_W = L["deck"]
RELIC_OFF, RELIC_ROWS, RELIC_W = L["relics"]
CHOICE_OFF, CHOICE_ROWS, CHOICE_W = L["choices"]

G_HP, G_MAX_HP, G_GOLD, G_FLOOR, G_ACT, G_SCREEN = 0, 1, 2, 3, 4, 6
SCREEN_REWARDS = N.SCREEN_NAMES.index("REWARDS")
SCREEN_REST = N.SCREEN_NAMES.index("REST")
K_CARD = N.CHOICE_KINDS.index("CARD")
K_SKIP = N.CHOICE_KINDS.index("SKIP")


def _norm(s):
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


def _base(s):
    return re.sub(r"\+\d*$", "", str(s or ""))


# Run-history files use internal relic ids while observations use display names.  The teacher
# vocabulary is built from run-history names, so map each native display name to its internal alias.
_RELIC_DISPLAY_ALIASES = {}
for _internal, _display in _RELIC_INTERNAL_ALIASES.items():
    _RELIC_DISPLAY_ALIASES.setdefault(_norm(_display), []).append(_norm(_internal))


def _index(vocab, names, ids, aliases=None):
    """Human vocab index for every native id: -1 when the name is not in the human vocabulary."""
    key = {}
    for i, name in enumerate(vocab):
        key.setdefault(_norm(_base(name)), i)
    out = np.full(len(names), -1, np.int64)
    for j, (name, ident) in enumerate(zip(names, ids)):
        k = key.get(_norm(_base(name)))
        if k is None:
            k = key.get(_norm(_base(ident)))
        if k is None and aliases:
            for alt in aliases.get(_norm(_base(name)), ()):
                k = key.get(alt)
                if k is not None:
                    break
        if k is not None:
            out[j] = k
    return out


class CardPrior:
    """The human BC card model as a mask on a card-reward screen."""

    def __init__(self, path, device, top=1):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.cards = ck["card"]
        self.relics = ck["relic"]
        self.device = device
        self.top = max(1, min(int(top), 3))
        self.model = CardNet(len(self.cards), len(self.relics)).to(device)
        self.model.load_state_dict(ck["state"])
        self.model.eval()
        self.card_index = _index(self.cards, native.CARD_NAMES, native.CARD_IDS)
        self.relic_index = _index(self.relics, native.RELIC_NAMES, native.RELIC_NAMES,
                                   aliases=_RELIC_DISPLAY_ALIASES)

    def _features(self, obs):
        """obs: a batch [n, OBS_SIZE] (numpy).  Uses its reward-screen rows and returns their indices in that batch,
        so the full batch (collect/update) and a pre-filtered one (apply) both work."""
        screen = obs[:, G_OFF + G_SCREEN].round().astype(np.int64)
        sel = np.flatnonzero(screen == SCREEN_REWARDS)
        if not len(sel):
            return None
        obs = obs[sel]
        n = obs.shape[0]
        g = obs[:, G_OFF:G_OFF + G_W]
        deck = obs[:, DECK_OFF:DECK_OFF + DECK_ROWS * DECK_W].reshape(n, DECK_ROWS, DECK_W)
        relics = obs[:, RELIC_OFF:RELIC_OFF + RELIC_ROWS * RELIC_W].reshape(n, RELIC_ROWS, RELIC_W)
        choices = obs[:, CHOICE_OFF:CHOICE_OFF + CHOICE_ROWS * CHOICE_W].reshape(n, CHOICE_ROWS, CHOICE_W)

        # Deck and relic counts in the human BC vocabulary.  One column at a time keeps this vectorised.
        deck_ids = deck[..., 0].astype(np.int64)
        deck_vec = np.zeros((n, len(self.cards)), np.float32)
        mapped = np.full((n, DECK_ROWS), -1, np.int64)
        valid = deck_ids > 0
        mapped[valid] = self.card_index[deck_ids[valid] - 1]
        for j in range(DECK_ROWS):
            v = mapped[:, j]
            ok = v >= 0
            np.add.at(deck_vec, (np.flatnonzero(ok), v[ok]), 1.0)
        deck_vec = np.minimum(deck_vec, 5.0) / 5.0

        relic_ids = relics[..., 0].astype(np.int64)
        relic_vec = np.zeros((n, len(self.relics)), np.float32)
        mapped = np.full((n, RELIC_ROWS), -1, np.int64)
        valid = relic_ids > 0
        mapped[valid] = self.relic_index[relic_ids[valid] - 1]
        for j in range(RELIC_ROWS):
            v = mapped[:, j]
            ok = v >= 0
            relic_vec[np.flatnonzero(ok), v[ok]] = 1.0

        kind = choices[..., 0].astype(np.int64)
        good = choices[..., 5] > 0
        is_card = (kind == K_CARD) & good
        rows = np.flatnonzero(is_card.sum(1) == 3)
        if len(rows) == 0:
            return None
        opts = np.zeros((len(rows), 3), np.int64)
        acts = np.zeros((len(rows), 3), np.int64)
        skips = np.full(len(rows), -1, np.int64)
        keep = np.ones(len(rows), bool)
        for k, r in enumerate(rows):
            idx = np.flatnonzero(is_card[r])
            ids = choices[r, idx, 1].astype(np.int64)
            m = self.card_index[np.clip(ids - 1, 0, len(self.card_index) - 1)]
            if (m < 0).any():
                keep[k] = False
                continue
            opts[k] = m
            acts[k] = ACT_CHOOSE + idx
            si = np.flatnonzero((kind[r] == K_SKIP) & good[r])
            if len(si):
                skips[k] = ACT_CHOOSE + si[0]
        if not keep.any():
            return None
        rows, opts, acts, skips = rows[keep], opts[keep], acts[keep], skips[keep]

        hp = g[:, G_HP]
        max_hp = np.maximum(g[:, G_MAX_HP], 1.0)
        numeric = np.stack([
            g[:, G_FLOOR] / 56.0, g[:, G_ACT] / 4.0, hp / max_hp, max_hp / 100.0, g[:, G_GOLD] / 300.0,
            (deck[..., 0] > 0).sum(1) / 40.0, (relics[..., 0] > 0).sum(1) / 20.0,
        ], axis=1)[rows].astype(np.float32)
        return (torch.as_tensor(deck_vec[rows], device=self.device),
                torch.as_tensor(relic_vec[rows], device=self.device),
                torch.as_tensor(numeric, device=self.device),
                torch.as_tensor(opts, dtype=torch.long, device=self.device),
                sel[rows], acts, skips)

    def apply(self, o, m):
        feat = self._features(o.detach().cpu().numpy())
        if feat is None:
            return
        deck, relics, numeric, opts, rows, acts, skips = feat
        with torch.no_grad():
            logits = self.model(deck, relics, numeric, opts).float().cpu().numpy()
        for k, row in enumerate(rows.tolist()):
            row = int(row)          # absolute index in the batch passed to `_features`
            card_logits, skip_logit = logits[k, :3], logits[k, 3]
            ca = acts[k]
            if skip_logit >= card_logits.max():
                for a in ca:
                    m[row, int(a)] = False
            else:
                order = np.argsort(-card_logits)
                keep = {int(ca[i]) for i in order[:self.top]}
                for a in ca:
                    if int(a) not in keep:
                        m[row, int(a)] = False
                if skips[k] >= 0:       # BC chose a card: do not let the policy skip it and keep the thin deck
                    m[row, int(skips[k])] = False
            if not bool(m[row].any()):          # never leave a state with no legal action
                m[row, int(ca[0])] = True

    def log_prior(self, o, mask):
        """Soft prior for the same reward screens: [n, N_ACTIONS] log-probabilities, 0 elsewhere. It is added to the
        policy logits (``beta * log_prior``) instead of masking actions, so PPO can still move away from it."""
        out = np.zeros((len(o), N_ACTIONS), np.float32)
        feat = self._features(o)
        if feat is None:
            return out
        deck, relics, numeric, opts, rows, acts, skips = feat
        with torch.no_grad():
            logits = self.model(deck, relics, numeric, opts).float().cpu().numpy()
        for k, row in enumerate(rows.tolist()):
            choices = [(int(a), float(z)) for a, z in zip(acts[k], logits[k, :3])]
            if skips[k] >= 0:
                choices.append((int(skips[k]), float(logits[k, 3])))
            choices = [(a, z) for a, z in choices if a < N_ACTIONS and mask[row, a]]
            if not choices:
                continue
            z = np.array([z for _, z in choices], np.float64)
            z -= z.max()
            lp = z - np.log(np.exp(z).sum())
            for (a, _), p in zip(choices, lp):
                out[row, a] = p
        return out


class CampfirePrior:
    """The human BC campfire model as a soft prior: REST / SMITH / RECALL from the same seven state numbers."""

    def __init__(self, path, device):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.device = device
        self.model = nn.Sequential(nn.Linear(7, 64), nn.ReLU(), nn.Linear(64, 3))
        self.model.load_state_dict(ck["state"])
        self.model.to(device).eval()
        self.choices = list(ck.get("choices", ("REST", "SMITH", "RECALL")))

    def log_prior(self, o, mask):
        out = np.zeros((len(o), N_ACTIONS), np.float32)
        screen = o[:, G_OFF + G_SCREEN].round().astype(np.int64)
        rows = np.flatnonzero(screen == SCREEN_REST)
        if not len(rows):
            return out
        g = o[rows, G_OFF:G_OFF + G_W]
        deck = o[rows, DECK_OFF:DECK_OFF + DECK_ROWS * DECK_W].reshape(-1, DECK_ROWS, DECK_W)
        relics = o[rows, RELIC_OFF:RELIC_OFF + RELIC_ROWS * RELIC_W].reshape(-1, RELIC_ROWS, RELIC_W)
        hp = g[:, G_HP]
        max_hp = np.maximum(g[:, G_MAX_HP], 1.0)
        x = np.stack([g[:, G_FLOOR] / 56.0, g[:, G_ACT] / 4.0, hp / max_hp, max_hp / 100.0, g[:, G_GOLD] / 300.0,
                      (deck[..., 0] > 0).sum(1) / 40.0, (relics[..., 0] > 0).sum(1) / 20.0], 1).astype(np.float32)
        with torch.no_grad():
            logits = self.model(torch.as_tensor(x, device=self.device)).float().cpu().numpy()
        for k, row in enumerate(rows.tolist()):
            choices = [(ACT_CHOOSE + j, float(logits[k, j])) for j in range(min(3, len(self.choices)))]
            choices = [(a, z) for a, z in choices if a < N_ACTIONS and mask[row, a]]
            if not choices:
                continue
            z = np.array([z for _, z in choices], np.float64)
            z -= z.max()
            lp = z - np.log(np.exp(z).sum())
            for (a, _), p in zip(choices, lp):
                out[row, a] = p
        return out


class SoftBCPrior:
    """Human BC as a KL-style soft prior on out-of-combat choices: card rewards and campfires. ``log_prior`` is 0 on
    every other screen and action, so adding ``beta * log_prior`` to the policy logits changes only those choices."""

    def __init__(self, card_path, campfire_path, device, campfire_scale=1.0):
        self.card = CardPrior(card_path, device, top=1) if card_path else None
        self.campfire = CampfirePrior(campfire_path, device) if campfire_path else None
        self.campfire_scale = float(campfire_scale)
        self.device = device

    def log_prior(self, o, mask):
        o = o.detach().cpu().numpy() if torch.is_tensor(o) else np.asarray(o)
        mask = mask.detach().cpu().numpy() if torch.is_tensor(mask) else np.asarray(mask)
        out = np.zeros((len(o), N_ACTIONS), np.float32)
        if self.card is not None:
            out += self.card.log_prior(o, mask)
        if self.campfire is not None:
            out += self.campfire_scale * self.campfire.log_prior(o, mask)
        return torch.as_tensor(out, device=self.device)


class OOC:
    """Campfire rule plus the optional card prior, applied to a batch of observations and their mask."""

    def __init__(self, hp_threshold=0.5, card_prior=None):
        self.hp_threshold = float(hp_threshold)
        self.card_prior = card_prior

    def apply(self, o, m):
        g = o[:, G_OFF:G_OFF + G_W]
        screen = g[:, G_SCREEN].round().long()
        frac = g[:, G_HP] / g[:, G_MAX_HP].clamp(min=1)
        # Rest option 0, SMITH option 1 (GameContext::chooseCampfireOption).
        force = (screen == SCREEN_REST) & (frac >= self.hp_threshold) & m[:, ACT_CHOOSE + 1]
        m[force, ACT_CHOOSE] = False
        if self.card_prior is not None:
            self.card_prior.apply(o, m)
        return m
