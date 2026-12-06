"""Checks of ``VecEnv.fork`` (tree rollouts): a copy is exact and independent, and a run that was forked mid-play still
replays from its seed and actions alone.

    python verify/fork_check.py
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings"))
from sts_rl import native  # noqa: E402
from sts_rl.replay import resimulate  # noqa: E402
from sts_rl.vec import random_actions  # noqa: E402

ASC, K = 20, 4
# what a VecEnv episode has on top of the episode dict of a bare Env (what resimulate returns)
NOT_IN_RESIM = {"slot", "return", "length", "seed_string", "core", "index", "kept_for"}


def make(n, threads=1):
    v = native.VecEnv(n, ASC, threads, 0, True, True, ["silent"] * n, 0.0, 0, 0.0)
    return v


def step(v, rng, acts):
    assert v.step(np.asarray(acts, dtype=np.int32)) == 0
    return v.pop_episodes()


def one(v, rng, i):   # one uniformly random valid action of slot i
    return random_actions(np.array(v.mask[i], ndmin=2), rng)[0]


def expect_error(fn, what):
    try:
        fn()
    except (ValueError, IndexError) as e:
        print(f"  rejected as expected: {what} ({type(e).__name__})")
        return
    raise AssertionError(f"not rejected: {what}")


def same_obs(a, b):
    return np.array_equal(a, b)


def main():
    n = 8
    group = list(range(K))
    rng = np.random.default_rng(0)
    v = make(n)
    v.reset([1000 + 7 * i for i in range(n)])

    # ---- 1. the fork is exact
    for _ in range(12):
        step(v, rng, random_actions(np.array(v.mask), rng))
    assert v.mask[0].sum() >= 2, "slot 0 should be on a screen with a choice"
    assert not same_obs(v.obs[0], v.obs[1])
    v.fork([0] * (K - 1), group[1:])
    for d in group[1:]:
        assert same_obs(v.obs[d], v.obs[0]), f"obs of slot {d} differs from the source"
        assert np.array_equal(v.mask[d], v.mask[0]) and v.seed[d] == v.seed[0] and v.floor[d] == v.floor[0]
        assert not (v.terminated[d] or v.truncated[d] or v.won[d])
    print(f"1. fork is exact: {K - 1} copies of slot 0 at floor {int(v.floor[0])}, {int(v.mask[0].sum())} valid actions")

    # ---- 2. same actions -> same run; a diverging copy leaves the source alone
    ref = v.env(0)   # an independent copy, stepped apart from the VecEnv
    diverged, t = False, 0
    while not diverged:
        assert t < 200, "no screen with a choice came up"
        a = one(v, rng, 0)
        acts = [a if i in group else one(v, rng, i) for i in range(n)]
        if t >= 4 and v.mask[0].sum() >= 2:   # slot 1 goes its own way at the first real choice
            acts[1] = [x for x in np.flatnonzero(v.mask[0]) if x != a][-1]
            diverged = True
        step(v, rng, acts)
        assert ref.step(int(a)) and same_obs(ref.observe(), v.obs[0]), f"slot 0 drifted from the reference at t={t}"
        for d in (2, 3):
            assert same_obs(v.obs[d], v.obs[0]), f"slot {d} drifted from the source at t={t}"
        t += 1
    assert not same_obs(v.obs[1], v.obs[0]), "slot 1 did not leave the source"
    assert v.episode(1)["actions"][:-1] == v.episode(0)["actions"][:-1]
    assert v.episode(1)["actions"][-1] != v.episode(0)["actions"][-1]
    assert v.episode(2)["actions"] == v.episode(0)["actions"]
    print(f"2. copies step on their own: equal while the actions agree ({t} steps), apart once slot 1 took another "
          f"action (t={t - 1}), and the source is untouched by a copy's play")

    # ---- 3. bad calls
    expect_error(lambda: v.fork([0, 1], [1, 2]), "a slot both source and destination")
    expect_error(lambda: v.fork([0], [1, 2]), "lists of different lengths")
    expect_error(lambda: v.fork([0], [n]), "slot out of range")
    expect_error(lambda: v.fork([-1], [0]), "source out of range")
    print("3. bad calls are rejected")

    # ---- 4. a forked run replays from (seed, actions) alone
    v = make(n)
    v.reset([2000 + 7 * i for i in range(n)])
    for _ in range(12):
        step(v, rng, random_actions(np.array(v.mask), rng))
    v.fork([0] * (K - 1), group[1:])
    for _ in range(200):   # slot 1 takes its own action at the first screen with a choice
        acts = random_actions(np.array(v.mask), rng)
        for i in group:
            acts[i] = acts[0]
        if v.mask[0].sum() >= 2:
            acts[1] = [x for x in np.flatnonzero(v.mask[0]) if x != acts[0]][-1]
            break
        step(v, rng, acts)
    episodes, steps = {}, 0
    while len(episodes) < n and steps < 20000:
        for ep in step(v, rng, random_actions(np.array(v.mask), rng)):
            episodes.setdefault(ep["slot"], ep)
        steps += 1
    assert len(episodes) == n, f"only {len(episodes)} of {n} runs finished in {steps} steps"
    assert episodes[0]["seed"] == episodes[2]["seed"] == episodes[3]["seed"] == 2000, "forked slots report the source seed"
    assert episodes[1]["seed"] == 2000 and episodes[1]["actions"] != episodes[0]["actions"]
    for slot, ep in sorted(episodes.items()):
        again = resimulate(ep)
        diff = [k for k in ep if k not in NOT_IN_RESIM and k in again and ep[k] != again[k]]
        missing = [k for k in ep if k not in NOT_IN_RESIM and k not in again]
        assert not diff and not missing, f"slot {slot}: replay differs in {diff}, missing {missing}"
    print(f"4. all {len(episodes)} finished runs replay exactly from seed + actions "
          f"({len(episodes[0]['actions'])} and {len(episodes[1]['actions'])} actions for the two branches of seed 2000)")

    # ---- 5. cost at training size
    n = 2048
    v = make(n, threads=16)
    v.reset(list(range(n)))
    for _ in range(40):
        step(v, rng, random_actions(np.array(v.mask), rng))
    src = [g * K for g in range(n // K) for _ in range(K - 1)]
    dst = [g * K + j for g in range(n // K) for j in range(1, K)]
    t0 = time.perf_counter()
    v.fork(src, dst)
    print(f"5. forking {len(dst)} slots of {n} takes {(time.perf_counter() - t0) * 1e3:.1f} ms")


if __name__ == "__main__":
    main()
    print("fork check: OK")
