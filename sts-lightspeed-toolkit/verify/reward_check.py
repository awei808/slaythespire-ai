"""Checks of the reward shaping knobs (per-act weights, turn cost, combat base and relics).

    python verify/reward_check.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings"))
from sts_rl import RewardConfig, native  # noqa: E402

N = 16


def row(hp=70, max_hp=70, gold=0, floor=1, act=1, in_battle=0, room=0):
    o = np.zeros(N, np.float32)
    o[[0, 1, 2, 3, 4, 7, 8]] = [hp, max_hp, gold, floor, act, in_battle, room]
    return o


def main():
    zero = lambda n: np.zeros(n, bool)   # noqa: E731
    # the default weights are unchanged: a step that changes nothing pays nothing
    assert RewardConfig().compute(np.stack([row()]), np.stack([row()]), zero(1), zero(1))[0] == 0

    # floor: the per-act weights replace the scalar, and only the climb pays
    c = RewardConfig(floor_by_act=(0.1, 0.15, 0.2, 0.25))
    b = np.stack([row(floor=5, act=1), row(floor=5, act=2), row(floor=5, act=3), row(floor=5, act=4)])
    a = np.stack([row(floor=6, act=1), row(floor=6, act=2), row(floor=6, act=3), row(floor=6, act=4)])
    assert np.allclose(c.compute(b, a, zero(4), zero(4)), [0.1, 0.15, 0.2, 0.25])
    assert np.allclose(c.compute(a, a, zero(4), zero(4)), 0), "no climb, no pay"

    # hp: a point lost early costs more than the same point lost late, and nothing where the weight is zero
    c = RewardConfig(hp_by_act=(0.3, 0.15, 0.05, 0.0))
    b = np.stack([row(hp=70, act=1), row(hp=70, act=2), row(hp=70, act=3)])
    a = b.copy()
    a[:, 0] = 60
    r = c.compute(b, a, zero(3), zero(3))
    assert np.allclose(r, [-0.3 * 10 / 70, -0.15 * 10 / 70, -0.05 * 10 / 70])

    # healing counts heal_scale; damage is unchanged
    c = RewardConfig(hp_by_act=(0.3, 0.15, 0.05, 0.0), heal_scale=0.5)
    b = np.stack([row(hp=50), row(hp=50)])
    a = np.stack([row(hp=40), row(hp=60)])
    assert np.allclose(c.compute(b, a, zero(2), zero(2)), [-0.3 * 10 / 70, 0.3 * 10 * 0.5 / 70])

    # battle/idle HP layering scales the hp term only; damage in battle keeps its weight, idle damage is halved
    c = RewardConfig(hp=0.5, hp_battle_scale=1.0, hp_idle_scale=0.5)
    b = np.stack([row(hp=70, in_battle=1), row(hp=70, in_battle=0)])
    a = np.stack([row(hp=60, in_battle=1), row(hp=60, in_battle=0)])
    assert np.allclose(c.compute(b, a, zero(2), zero(2)), [-0.5 * 10 / 70, -0.5 * 10 / 70 * 0.5])

    # human hp reference: paid only when the floor goes up; above the human line pays, below costs
    c = RewardConfig(floor=0.0, human_hp=0.5, human_hp_by_floor=(0.5, 0.4))
    b = np.stack([row(floor=1, hp=60, max_hp=100), row(floor=2, hp=60, max_hp=100), row(floor=1, hp=30, max_hp=100)])
    a = np.stack([row(floor=2, hp=60, max_hp=100), row(floor=2, hp=30, max_hp=100), row(floor=2, hp=30, max_hp=100)])
    r = c.compute(b, a, zero(3), zero(3))
    assert np.allclose(r, [0.1, 0.0, -0.05])

    # turn: paid on the end-turn action only; 20 * step is "one turn costs twenty steps"
    c = RewardConfig(step=-0.0005, turn=-0.01)
    r = c.compute(np.stack([row()] * 2), np.stack([row()] * 2), zero(2), zero(2), np.array([True, False]))
    assert np.allclose(r, [-0.0105, -0.0005])
    assert np.isclose(c.turn, 20 * c.step)

    # the scalar weights still work when no schedule is set, and win / loss are untouched
    c = RewardConfig(floor=0.1, hp=0.5, win=1.0, loss=-0.5)
    b = np.stack([row(floor=5, hp=70), row(floor=5, hp=70)])
    a = np.stack([row(floor=6, hp=63), row(floor=5, hp=70)])
    r = c.compute(b, a, np.array([True, False]), np.array([False, True]))
    assert np.allclose(r, [0.1 + 0.5 * (-7 / 70) + 1.0, -0.5])

    # every fight pays the combat base; elite/boss are optional extra bonuses
    c = RewardConfig(combat=0.05)
    b = np.stack([row(in_battle=1, room=0), row(in_battle=1, room=4), row(in_battle=1, room=7)])
    a = np.stack([row(in_battle=0), row(in_battle=0), row(in_battle=0)])
    assert np.allclose(c.compute(b, a, zero(3), zero(3)), 0.05)
    c = RewardConfig(combat=0.05, elite=0.2, boss=0.5)
    assert np.allclose(c.compute(b, a, zero(3), zero(3)), [0.05, 0.25, 0.55])

    # relic: pay new ids once; boss-tier ids use boss_relic; removal pays nothing
    boss_id = next(i + 1 for i, f in enumerate(native.RELIC_FACTS) if f[3] > 0)
    plain_id = 1
    assert native.RELIC_FACTS[plain_id - 1][3] == 0
    c = RewardConfig(relic=0.15, boss_relic=0.45)
    b_rel = np.zeros((4, 4), np.int64)
    a_rel = b_rel.copy()
    a_rel[0, 0] = plain_id
    a_rel[1, 0] = boss_id
    a_rel[2, :2] = [plain_id, boss_id]
    b_rel[3, 0] = plain_id          # removed: no reward
    r = c.compute(np.stack([row()] * 4), np.stack([row()] * 4), zero(4), zero(4),
                  before_relics=b_rel, after_relics=a_rel)
    assert np.allclose(r, [0.15, 0.45, 0.60, 0.0])

    # full observations are accepted too: the relic block is read automatically
    off, rows, width = native.OBS_LAYOUT["relics"]
    o0 = np.zeros((2, native.OBS_SIZE), np.float32)
    o1 = o0.copy()
    o1[0, off] = plain_id
    o1[1, off] = boss_id
    assert np.allclose(c.compute(o0, o1, zero(2), zero(2)), [0.15, 0.45])
    print("reward check: OK")


if __name__ == "__main__":
    main()
