"""Checks of the reward shaping knobs (per-act weights and the turn cost).

    python verify/reward_check.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings"))
from sts_rl import RewardConfig  # noqa: E402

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
    print("reward check: OK")


if __name__ == "__main__":
    main()
