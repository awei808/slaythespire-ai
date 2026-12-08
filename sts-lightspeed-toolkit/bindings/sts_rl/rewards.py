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

    def to_dict(self) -> dict:
        return asdict(self)

    def compute(self, before: np.ndarray, after: np.ndarray, won: np.ndarray, lost: np.ndarray,
                end_turn: Optional[np.ndarray] = None, before_relics: Optional[np.ndarray] = None,
                after_relics: Optional[np.ndarray] = None) -> np.ndarray:
        """before / after: [n, OBS_SIZE] observations; won / lost: [n] bools; end_turn: [n] bools (the action was
        end turn). before_relics / after_relics: optional [n, R] relic-id arrays; when omitted and the observations are
        full, they are read from the relic block. Returns float32 [n]."""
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
        return r.astype(np.float32)
