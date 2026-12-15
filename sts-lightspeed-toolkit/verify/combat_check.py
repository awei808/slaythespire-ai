"""Sanity checks for the single-fight scenario API (CombatScenario / VecEnv.set_combat_scenarios).

    python verify/combat_check.py [fights.jsonl]

Starts a batch on real rows from human_fights.py, checks the pre-fight hp/max_hp and encounter in the episode log,
plays random legal actions until every slot has ended at least once, and checks that slots advance through the
scenario list. No model and no GPU are needed.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bindings"))
from sts_rl import native  # noqa: E402

DEFAULT = ROOT.parent / "data" / "sts_human" / "final_2020_11_30" / "fights_silent_a20.jsonl"


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    if not rows:
        raise SystemExit("no scenarios")
    n = min(64, len(rows))
    v = native.VecEnv(n, 20, 8, 300, True, True, "SILENT")
    v.set_combat_scenarios(rows)
    assert v.combat_mode
    assert (v.scenario == np.arange(n)).all(), "slots should start at distinct scenarios"
    for i in range(n):
        # at-battle-start relic heals (Blood Vial etc.) can raise hp above the pre-fight floor hp
        assert rows[i]["hp"] <= v.obs[i, 0] <= rows[i]["max_hp"], (i, v.obs[i, 0], rows[i]["hp"])
        assert v.obs[i, 1] == rows[i]["max_hp"]
        assert v.mask[i].sum() > 0
    rng = np.random.default_rng(0)
    ended = np.zeros(n, bool)
    seen = set(range(n))
    for t in range(400):
        a = np.zeros(n, np.int32)
        for i in range(n):
            legal = np.flatnonzero(v.mask[i])
            a[i] = int(rng.choice(legal)) if len(legal) else 0
        v.step(a)
        ended |= (v.terminated > 0) | (v.truncated > 0)
        seen.update(int(x) for x in v.scenario)
        if ended.all():
            break
    eps = v.pop_episodes()
    assert ended.all(), f"only {ended.sum()}/{n} scenarios ended"
    assert len(eps) >= n
    for e in eps[:n]:
        assert e["path"] and e["path"][-1]["fought"], e
        assert e["path"][-1]["hp_after"] >= 0
    assert len(seen) > n, "scenarios did not advance"
    print(f"combat check: OK ({len(eps)} fights, {len(seen)} scenario ids, {t + 1} steps)")


if __name__ == "__main__":
    main()
