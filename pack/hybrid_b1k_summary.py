"""Paired summary of a hybrid B1k eval against the 46M B1k baseline.

    python pack/hybrid_b1k_summary.py runs/eval_B1k_46m/eval_seeds.jsonl runs/eval_B1k_hybrid_strat10m/eval_seeds.jsonl

Prints the paired floor delta with a 95% CI, win flips, and per-act / skip / deck / turns / death splits.
"""
import json
import math
import statistics as st
import sys
from collections import Counter, defaultdict


def load(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[int(r["seed"])] = r
    return out


def mean(xs):
    return st.mean(xs) if xs else float("nan")


def ci95(d):
    if len(d) < 2:
        return [float("nan"), float("nan")]
    se = st.stdev(d) / math.sqrt(len(d))
    return [st.mean(d) - 1.96 * se, st.mean(d) + 1.96 * se]


def main():
    base_path = sys.argv[1] if len(sys.argv) > 1 else "runs/eval_B1k_46m/eval_seeds.jsonl"
    cand_path = sys.argv[2] if len(sys.argv) > 2 else "runs/eval_B1k_hybrid_strat10m/eval_seeds.jsonl"
    out_path = sys.argv[3] if len(sys.argv) > 3 else "runs/b1k_hybrid_summary.json"
    b, c = load(base_path), load(cand_path)
    seeds = sorted(set(b) & set(c))
    if not seeds:
        raise SystemExit("no common seeds")
    rows = [(b[s], c[s]) for s in seeds]
    d = [y["floor"] - x["floor"] for x, y in rows]
    out = {
        "seeds": len(seeds),
        "baseline_floor_mean": mean([x["floor"] for x, _ in rows]),
        "candidate_floor_mean": mean([y["floor"] for _, y in rows]),
        "paired_floor_delta": mean(d),
        "paired_floor_delta_ci95": ci95(d),
        "paired_floor_delta_median": st.median(d),
        "paired_floor_better": sum(1 for v in d if v > 0),
        "paired_floor_worse": sum(1 for v in d if v < 0),
        "paired_floor_same": sum(1 for v in d if v == 0),
        "baseline_win": mean([1.0 if x["won"] else 0.0 for x, _ in rows]),
        "candidate_win": mean([1.0 if y["won"] else 0.0 for _, y in rows]),
        "baseline_act_mean": mean([x["act"] for x, _ in rows]),
        "candidate_act_mean": mean([y["act"] for _, y in rows]),
        "baseline_skip": mean([x["skip"] for x, _ in rows if x.get("skip") is not None]),
        "candidate_skip": mean([y["skip"] for _, y in rows if y.get("skip") is not None]),
        "baseline_upgrades": mean([x.get("upgrades", 0) for x, _ in rows]),
        "candidate_upgrades": mean([y.get("upgrades", 0) for _, y in rows]),
        "baseline_deck": mean([x.get("deck", 0) for x, _ in rows]),
        "candidate_deck": mean([y.get("deck", 0) for _, y in rows]),
        "baseline_turns": mean([x.get("turns_total", 0) for x, _ in rows]),
        "candidate_turns": mean([y.get("turns_total", 0) for _, y in rows]),
        "baseline_fights": mean([x.get("fights", 0) for x, _ in rows]),
        "candidate_fights": mean([y.get("fights", 0) for _, y in rows]),
    }
    # act reached / death act
    out["baseline_act_counts"] = Counter(int(x["act"]) for x, _ in rows)
    out["candidate_act_counts"] = Counter(int(y["act"]) for _, y in rows)
    # paired delta split by the baseline's death room, to see where a gain would come from
    split = defaultdict(list)
    for x, y in rows:
        room = (x.get("death") or {}).get("room", "?") if isinstance(x.get("death"), dict) else "?"
        act = (x.get("death") or {}).get("act", 0) if isinstance(x.get("death"), dict) else 0
        split[f"act{act}_{room}"].append(y["floor"] - x["floor"])
    out["paired_delta_by_baseline_death"] = {
        k: {"n": len(v), "delta": mean(v)} for k, v in sorted(split.items(), key=lambda kv: -len(kv[1]))[:12]}
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False, default=str)


if __name__ == "__main__":
    main()
