"""Build the large v2.1 AI+human combat archive and its seed-group-disjoint split.

The human source is the post-2020-11-30 rebuilt ``fights_silent_a20.jsonl`` (kept whole).
AI banks are single-fight JSONLs extracted from recorded full-run episodes (``ai_fights.py``).
All rows with act >= 2 are kept; act 1 rows are deterministically reservoir-sampled to fill
``--ai-cap`` total AI rows, so 1M+ old act-1-heavy rows do not overwhelm the 15 GB host.  Every
source gets a disjoint run-id offset, then the output is shuffled and split 80/10/10 by whole
``run_seed`` groups so AI episodes sharing a seed (or multiple banks sharing a seed) never
straddle train/val/test.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

HUMAN_RUN_OFFSET = 10_000_000_000
AI_RUN_BASE = 60_000_000_000
AI_RUN_STRIDE = 1_000_000_000


def count_acts(path):
    c = Counter()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                c[int(json.loads(line).get("act", 0))] += 1
    return c


def reservoir_add(reservoir, row, seen, quota, rng):
    if quota <= 0:
        return
    if len(reservoir) < quota:
        reservoir.append(row)
    else:
        j = rng.randrange(seen)
        if j < quota:
            reservoir[j] = row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", required=True)
    ap.add_argument("--ai", action="append", required=True,
                    help="AI single-fight JSONL; repeat for multiple banks")
    ap.add_argument("--ai-core", action="append", default=None,
                    help="simulator CORE_VERSION for the matching --ai bank (repeat in the same order)")
    ap.add_argument("--out-data", required=True)
    ap.add_argument("--out-split", required=True)
    ap.add_argument("--ai-cap", type=int, default=500_000,
                    help="target total AI rows after removing excess act-1 rows")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    human = [json.loads(line) for line in open(a.human, encoding="utf-8") if line.strip()]
    if not human:
        raise SystemExit("empty human file")
    for r in human:
        assert r.get("build_version"), "human scenario without build_version"
        r["run"] = int(r["run"]) + HUMAN_RUN_OFFSET
        r["source"] = "human"

    act_counts = [count_acts(p) for p in a.ai]
    cores = a.ai_core or [""] * len(a.ai)
    if len(cores) != len(a.ai):
        raise SystemExit(f"--ai-core count {len(cores)} != --ai count {len(a.ai)}")
    if any(not c for c in cores):
        raise SystemExit("--ai-core is required for every --ai bank (provenance)")
    total_non_act1 = sum(sum(v for k, v in c.items() if k != 1) for c in act_counts)
    total_act1 = sum(c.get(1, 0) for c in act_counts)
    act1_quota = max(0, a.ai_cap - total_non_act1)
    if total_act1 and act1_quota > total_act1:
        act1_quota = total_act1
    quotas = []
    remaining = act1_quota
    for i, c in enumerate(act_counts):
        if i == len(act_counts) - 1:
            q = min(remaining, c.get(1, 0))
        else:
            q = min(c.get(1, 0), int(round(act1_quota * c.get(1, 0) / max(1, total_act1))))
        quotas.append(q)
        remaining -= q

    rows = []
    report_inputs = []
    for i, (path, c, q1) in enumerate(zip(a.ai, act_counts, quotas)):
        offset = AI_RUN_BASE + i * AI_RUN_STRIDE
        rng = random.Random(a.seed * 1000003 + i)
        kept = []
        act1_res = []
        seen_act1 = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                act = int(r.get("act", 0))
                if act == 1:
                    seen_act1 += 1
                    if q1 <= 0:
                        continue
                    reservoir_add(act1_res, r, seen_act1, q1, rng)
                else:
                    kept.append(r)
        selected = kept + act1_res
        random.Random(a.seed * 7919 + i).shuffle(selected)
        bank = Path(path).stem
        for r in selected:
            r["run"] = int(r["run"]) + offset
            r["source"] = "ai"
            r["ai_bank"] = bank
            rows.append(r)
        report_inputs.append({
            "bank": bank, "core": cores[i],
            "path": str(Path(path).resolve()), "rows_in": sum(c.values()), "act1_in": c.get(1, 0),
            "act1_kept": len(act1_res), "act2plus_kept": len(kept), "rows_kept": len(selected),
            "runs_in": len({int(r["run"]) - offset for r in selected}),
        })
        print(f"{Path(path).name}: {sum(c.values())} -> {len(selected)} "
              f"(act1 {len(act1_res)}/{c.get(1, 0)}, act2+ {len(kept)})", flush=True)

    rows += human
    random.Random(a.seed ^ 0x5DEECE66D).shuffle(rows)

    seeds = {}
    for r in rows:
        if "run_seed" not in r:
            raise SystemExit(f"row without run_seed (run {r.get('run')})")
        seeds.setdefault(int(r["run_seed"]), set()).add(int(r["run"]))
    seed_order = sorted(seeds)
    random.Random(a.seed ^ 0x9E3779B97F4A7C15).shuffle(seed_order)
    all_runs = {int(r["run"]) for r in rows}
    target_test = max(1, int(round(len(all_runs) * 0.10)))
    target_val = max(1, int(round(len(all_runs) * 0.10)))
    test_runs, val_runs = set(), set()
    for s in seed_order:
        if len(test_runs) < target_test:
            test_runs |= seeds[s]
        elif len(val_runs) < target_val:
            val_runs |= seeds[s]
        else:
            break
    train_runs = all_runs - test_runs - val_runs
    sets = {"train": train_runs, "val": val_runs, "test": test_runs}
    assert sum(len(v) for v in sets.values()) == len(all_runs)
    assert not (train_runs & val_runs or train_runs & test_runs or val_runs & test_runs)

    Path(a.out_data).parent.mkdir(parents=True, exist_ok=True)
    by_split = {k: [] for k in ("train", "val", "test")}
    split_of_run = {run: name for name, rs in sets.items() for run in rs}
    for r in rows:
        by_split[split_of_run[int(r["run"])]].append(r)
    with open(a.out_data, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    def block(rs, runs):
        return {
            "scenarios": len(rs),
            "runs": sorted(runs),
            "source": dict(sorted(Counter(str(r.get("source")) for r in rs).items())),
            "act": dict(sorted(Counter(str(int(r.get("act", 0))) for r in rs).items())),
            "room": dict(sorted(Counter(str(int(r.get("room", 0))) for r in rs).items())),
            "run_seeds": {src: sorted({int(r["run_seed"]) for r in rs if str(r.get("source")) == src})
                          for src in sorted({str(r.get("source")) for r in rs})},
        }

    report = {
        "generated_by": "tools/build_v21_archive.py",
        "seed": a.seed,
        "ai_cap": a.ai_cap,
        "human_run_offset": HUMAN_RUN_OFFSET,
        "ai_run_base": AI_RUN_BASE,
        "ai_run_stride": AI_RUN_STRIDE,
        "inputs": {
            "human": {"path": str(Path(a.human).resolve()), "rows": len(human),
                      "runs": len({int(r["run"]) - HUMAN_RUN_OFFSET for r in human}),
                      "builds": dict(sorted(Counter(str(r["build_version"]) for r in human).items()))},
            "ai": report_inputs,
        },
        "output": {"path": str(Path(a.out_data).resolve()), "scenarios": len(rows),
                   "runs": len(all_runs)},
        "split_by": "run_seed groups, 80/10/10, seeded shuffle",
        "splits": {},
    }
    for name in ("train", "val", "test"):
        b = block(by_split[name], sets[name])
        report["splits"][name] = b
        print(f"  {name:5s} runs {len(sets[name]):5d} scenarios {b['scenarios']:6d} "
              f"source {b['source']} act {b['act']}", flush=True)
    Path(a.out_split).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_split).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} scenarios ({sum(len(v) for v in sets.values())} runs) -> {a.out_data}", flush=True)


if __name__ == "__main__":
    main()
