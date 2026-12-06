"""Rewards from observation deltas. The trainer owns the weights; these are only starting points.

Reward for a step = sum of the enabled terms between the observation before and after it (after = final_obs when the
run ended). All inputs are player-visible numbers from the observation's global block.

Act 4: beating the act 3 boss pays ``win`` whether the run ends there (no keys) or goes on to act 4 (all three keys),
so taking the keys never costs the act 3 reward. Entering act 4 also pays ``act4``; beating the Heart pays ``heart``
(in place of a second ``win``). ``key`` is paid per key picked up (ruby, emerald, sapphire).

``hp_by_act`` / ``floor_by_act`` replace ``hp`` / ``floor`` with four weights, one per act: the same step pays more
(or less) late in the run. ``turn`` is paid on each end-turn action (the action, not a clock): ``turn = 20 * step``
is "one turn costs twenty steps".
"""
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np

G_HP, G_MAX_HP, G_GOLD, G_FLOOR, G_ACT = 0, 1, 2, 3, 4
G_IN_BATTLE, G_ROOM = 7, 8   # G_ROOM = Room + 1 (sim/include/constants/Rooms.h: ELITE 3, BOSS 6)
ROOM_ELITE, ROOM_BOSS = 3 + 1, 6 + 1
G_KEYS = slice(12, 15)   # red, green, blue key flags


@dataclass
class RewardConfig:
    win: float = 1.0           # the act 3 boss is beaten (the run is won, or it goes on to act 4)
    act4: float = 0.0          # act 4 is entered (all three keys), on top of win
    heart: float = 1.0         # the Heart is beaten (the act 4 win)
    key: float = 0.0           # per key picked up
    loss: float = 0.0          # the player died
    floor: float = 0.01        # per floor climbed (55 floors to the Heart)
    act: float = 0.0           # per act finished (counted when the act number goes up)
    combat: float = 0.0        # per fight won (any room but elite / boss; event fights included)
    elite: float = 0.0         # per elite fight won
    boss: float = 0.0          # per boss fight won (the act reward comes later, when the act number goes up)
    hp: float = 0.0            # per point of hp change, as a fraction of max hp (negative when hurt)
    hp_by_act: Optional[tuple] = None   # four weights (act 1..4) replacing hp when set: e.g. (0.2, 0.1, 0.05, 0)
    max_hp: float = 0.0        # per point of max hp change
    gold: float = 0.0          # per point of gold change
    gold_earned: float = 0.0   # per point of gold gained: holding it pays nothing, spending or losing it costs nothing
    step: float = 0.0          # per env step (negative = time pressure)
    turn: float = 0.0          # per turn ended (the end-turn action; 20 * step = "one turn costs twenty steps")
    floor_by_act: Optional[tuple] = None   # four weights (act 1..4) replacing floor when set: e.g. (0.1, 0.15, 0.2, 0.25)

    def to_dict(self) -> dict:
        return asdict(self)

    def compute(self, before: np.ndarray, after: np.ndarray, won: np.ndarray, lost: np.ndarray,
                end_turn: Optional[np.ndarray] = None) -> np.ndarray:
        """before / after: [n, OBS_SIZE] observations; won / lost: [n] bools; end_turn: [n] bools (the action was
        end turn). Returns float32 [n]."""
        b, a = before[:, :16].astype(np.float64), after[:, :16].astype(np.float64)
        r = np.zeros(len(before))
        ai = np.clip(a[:, G_ACT].astype(np.int64), 1, 4) - 1 if (self.hp_by_act is not None
                                                                  or self.floor_by_act is not None) else None
        if self.floor or self.floor_by_act is not None:
            w = self.floor if self.floor_by_act is None else np.asarray(self.floor_by_act, np.float64)[ai]
            r += w * np.maximum(a[:, G_FLOOR] - b[:, G_FLOOR], 0)
        if self.combat or self.elite or self.boss:
            won_fight = (b[:, G_IN_BATTLE] > 0) & (a[:, G_IN_BATTLE] == 0) & ~lost & (a[:, G_HP] > 0)
            room = b[:, G_ROOM]
            r += won_fight * np.where(room == ROOM_ELITE, self.elite, np.where(room == ROOM_BOSS, self.boss,
                                                                               self.combat))
        if self.act:
            r += self.act * np.maximum(a[:, G_ACT] - b[:, G_ACT], 0)
        if self.hp or self.hp_by_act is not None:
            w = self.hp if self.hp_by_act is None else np.asarray(self.hp_by_act, np.float64)[ai]
            r += w * (a[:, G_HP] - b[:, G_HP]) / np.maximum(b[:, G_MAX_HP], 1)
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
