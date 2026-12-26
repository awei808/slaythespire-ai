"""Checks of the training-only initial-deck start bundles (VecEnv / StsVecEnv).

    python verify/start_bundle_check.py

Covers deterministic per-seed bundle selection, all four bundles, share 0 / default no-bundle behavior, independence
from start_share / thin_share / modifier_share, auto reset (including the seed pool), evaluation-style real runs,
archive filtering, and replay of a bundled run.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings"))
from sts_rl import RunArchive, StsVecEnv, native  # noqa: E402
from sts_rl.replay import check as replay_check, resimulate  # noqa: E402
from sts_rl.vec import random_actions  # noqa: E402

ASC = 20
BUNDLE_NAMES = [
    ["Acrobatics", "Tactician", "Reflex"],
    ["Footwork", "Blur"],
    ["Grand Finale", "Backflip"],
    ["Catalyst", "Deadly Poison", "Noxious Fumes"],
]
BUNDLES = [[native.CARD_NAMES.index(name) for name in bundle] for bundle in BUNDLE_NAMES]
BUNDLE_SET = {tuple(bundle) for bundle in BUNDLES}


def make(n, **kw):
    return StsVecEnv(n=n, ascension=ASC, characters="silent", threads=1, **kw)


def start_cards(env, i):
    return tuple(env.episode(i).get("start_cards", ()))


def expect_value_error(fn, what):
    try:
        fn()
    except ValueError:
        print(f"  rejected as expected: {what}")
        return
    raise AssertionError(f"not rejected: {what}")


def main():
    # ---- 1. deterministic per seed, all four bundles, exact bundle appended to the starter deck
    n = 64
    seeds = [1000 + 17 * i for i in range(n)]
    env = make(n, start_bundles=BUNDLES, start_bundle_share=1.0)
    env.reset_seeds(seeds)
    chosen = [start_cards(env, i) for i in range(n)]
    assert all(sc in BUNDLE_SET for sc in chosen), "a run did not get exactly one bundle"
    assert set(chosen) == BUNDLE_SET, f"not all bundles appeared: {sorted(set(chosen))}"
    base = make(n)
    base.reset_seeds(seeds)
    for i, sc in enumerate(chosen):
        bundle_names = [native.CARD_NAMES[c] for c in sc]
        assert env.episode(i)["deck"] == base.episode(i)["deck"] + bundle_names, i
    env2 = make(16, start_bundles=BUNDLES, start_bundle_share=1.0)
    for off in range(0, n, 16):
        env2.reset_seeds(seeds[off:off + 16])
        assert [start_cards(env2, i) for i in range(16)] == chosen[off:off + 16], off
    print(f"1. deterministic per seed: {n} seeds -> all {len(BUNDLE_SET)} bundles, appended to the starter deck")

    # ---- 2. share 0 and the default emit no start_cards and match the old behavior
    env_zero = make(n, start_bundles=BUNDLES, start_bundle_share=0.0)
    obs_zero, _ = env_zero.reset_seeds(seeds)
    obs_default, _ = base.reset_seeds(seeds)
    assert all("start_cards" not in env_zero.episode(i) for i in range(n))
    assert all("start_cards" not in base.episode(i) for i in range(n))
    assert np.array_equal(obs_zero, obs_default)
    rand_a = make(n, start_share=0.5, start_max=6, thin_share=0.12)
    rand_b = make(n, start_share=0.5, start_max=6, thin_share=0.12, start_bundles=[], start_bundle_share=0.0)
    obs_a, _ = rand_a.reset_seeds(seeds)
    obs_b, _ = rand_b.reset_seeds(seeds)
    assert np.array_equal(obs_a, obs_b)
    for i in range(n):
        ea, eb = rand_a.episode(i), rand_b.episode(i)
        assert ea.get("start_cards") == eb.get("start_cards") and ea.get("start_thin") == eb.get("start_thin")
    print("2. share 0 and the no-bundle default emit no start_cards and match the old behavior")

    # ---- 3. bundle + existing start_share / thin_share / modifier_share: old draws preserved, bundle independent
    old = make(n, start_share=0.28, start_max=6, thin_share=0.12, modifier_share=0.4)
    new = make(n, start_share=0.28, start_max=6, thin_share=0.12, modifier_share=0.4,
               start_bundles=BUNDLES, start_bundle_share=1.0)
    old.reset_seeds(seeds)
    new.reset_seeds(seeds)
    saw_extra = saw_thin = saw_modifier = False
    for i in range(n):
        eo, en = old.episode(i), new.episode(i)
        old_sc = tuple(eo.get("start_cards", ()))
        new_sc = start_cards(new, i)
        assert bool(eo.get("start_thin", False)) == bool(en.get("start_thin", False)), i
        assert int(eo.get("modifier", 0)) == int(en.get("modifier", 0)), i
        matched = [b for b in BUNDLES if len(new_sc) >= len(b) and new_sc[-len(b):] == tuple(b)]
        assert len(matched) == 1, (i, new_sc)
        bundle = matched[0]
        assert new_sc[:-len(bundle)] == old_sc, (i, old_sc, new_sc)
        assert tuple(bundle) == chosen[i], "bundle choice changed with start_share/thin_share/modifier_share"
        saw_extra |= bool(old_sc)
        saw_thin |= bool(eo.get("start_thin", False))
        saw_modifier |= int(eo.get("modifier", 0)) != 0
    assert saw_extra and saw_thin and saw_modifier, (saw_extra, saw_thin, saw_modifier)
    print("3. bundle + start_share/thin_share/modifier_share: existing draws preserved, bundle independent")

    # ---- 4. auto reset (no pool) uses the next seed and the same bundle mapping
    n = 8
    seeds = [5000 + 13 * i for i in range(n)]
    env = make(n, max_steps=1, start_bundles=BUNDLES, start_bundle_share=1.0)
    env.reset_seeds(seeds)
    rng = np.random.default_rng(0)
    _, _, _, _, info = env.step(random_actions(np.array(env.action_masks()), rng))
    assert len(info["episodes"]) == n
    assert all(tuple(ep["start_cards"]) in BUNDLE_SET for ep in info["episodes"])
    next_seeds = [s + n for s in seeds]
    ref = make(n, start_bundles=BUNDLES, start_bundle_share=1.0)
    ref.reset_seeds(next_seeds)
    for i, s in enumerate(next_seeds):
        assert int(env.native.seed[i]) == s
        assert start_cards(env, i) == start_cards(ref, i) in BUNDLE_SET
    print("4. auto reset (no pool) keeps deterministic bundle selection for the next seed")

    # ---- 5. seed-pool auto reset draws pool seeds FIFO and selects their bundles
    n = 6
    init = [7000 + 17 * i for i in range(n)]
    pool = [9000 + 29 * i for i in range(n)]
    env = make(n, max_steps=1, start_bundles=BUNDLES, start_bundle_share=1.0)
    env.reset_seeds(init)
    env.set_seed_pool(pool)
    _, _, _, _, info = env.step(random_actions(np.array(env.action_masks()), rng))
    assert len(info["episodes"]) == n and env.seed_pool_size() == 0
    ref = make(n, start_bundles=BUNDLES, start_bundle_share=1.0)
    ref.reset_seeds(pool)
    for i in range(n):
        assert int(env.native.seed[i]) == pool[i]
        assert start_cards(env, i) == start_cards(ref, i) in BUNDLE_SET
    print("5. seed-pool auto reset uses the pool seed and its deterministic bundle")

    # ---- 6. evaluation-style env (no bundles) stays real
    eval_env = make(8, max_steps=20)
    eval_env.reset_seeds(seeds[:8])
    for i in range(8):
        ep = eval_env.episode(i)
        assert "start_cards" not in ep and "start_thin" not in ep and int(ep.get("modifier", 0)) == 0
    done = []
    while len(done) < 8:
        _, _, _, _, info = eval_env.step(random_actions(np.array(eval_env.action_masks()), rng))
        done += info["episodes"]
    assert all("start_cards" not in e and "start_thin" not in e and int(e.get("modifier", 0)) == 0 for e in done)
    print("6. evaluation-style env (no bundles) stays real")

    # ---- 7. archive filtering is untouched: bundled runs are not archived, real runs are
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        arch = RunArchive(root / "bundled", keep_wins=0, keep_top=0, keep_floor=0)
        env = make(4, max_steps=1, start_bundles=BUNDLES, start_bundle_share=1.0, archive=arch)
        env.reset_seeds([11000 + i for i in range(4)])
        _, _, _, _, info = env.step(random_actions(np.array(env.action_masks()), rng))
        assert len(info["episodes"]) == 4 and all("start_cards" in e for e in info["episodes"])
        arch.close()
        assert (root / "bundled" / "episodes.jsonl").read_text(encoding="utf-8").strip() == ""
        arch_real = RunArchive(root / "real", keep_wins=0, keep_top=0, keep_floor=0)
        env_real = make(4, max_steps=1, archive=arch_real)
        env_real.reset_seeds([12000 + i for i in range(4)])
        _, _, _, _, info = env_real.step(random_actions(np.array(env_real.action_masks()), rng))
        assert len(info["episodes"]) == 4 and all("start_cards" not in e for e in info["episodes"])
        arch_real.close()
        lines = (root / "real" / "episodes.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 4 and all("start_cards" not in json.loads(line) for line in lines)
    print("7. archive keeps real runs and drops bundled runs")

    # ---- 8. a bundled episode replays from its recorded seed + start_cards + actions
    env = make(4, max_steps=25, start_bundles=BUNDLES, start_bundle_share=1.0)
    env.reset_seeds([13000 + 31 * i for i in range(4)])
    eps = []
    while len(eps) < 4:
        _, _, _, _, info = env.step(random_actions(np.array(env.action_masks()), rng))
        eps += info["episodes"]
    for ep in eps:
        assert tuple(ep["start_cards"]) in BUNDLE_SET
        again = resimulate(ep)
        assert again["start_cards"] == ep["start_cards"] and again["actions"] == ep["actions"]
        assert not replay_check(ep, again), replay_check(ep, again)
    print(f"8. bundled runs replay exactly ({len(eps)} short episodes)")

    # ---- 9. invalid options are rejected
    expect_value_error(lambda: make(2, start_bundles=[["NotACard"]], start_bundle_share=1.0), "unknown card name")
    expect_value_error(lambda: make(2, start_bundles=[[]], start_bundle_share=1.0), "empty bundle")
    expect_value_error(lambda: make(2, start_bundles=BUNDLES, start_bundle_share=-0.1), "negative share")
    expect_value_error(lambda: make(2, start_bundles=BUNDLES, start_bundle_share=1.1), "share > 1")
    expect_value_error(lambda: make(2, start_bundles=[], start_bundle_share=0.5), "share > 0 without bundles")
    print("9. invalid start bundle options are rejected")


if __name__ == "__main__":
    main()
    print("start bundle check: OK")
