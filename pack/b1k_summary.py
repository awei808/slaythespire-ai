import json
import math
import statistics
import sys

BASE = "runs/eval_B1k_46m/eval_seeds.jsonl"
CAND = "runs/eval_B1k_strat10m/eval_seeds.jsonl"


def load(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[int(r["seed"])] = r
    return out


def mean(xs):
    return statistics.mean(xs) if xs else 0.0


def med(xs):
    return statistics.median(xs) if xs else 0.0


def main():
    b, c = load(BASE), load(CAND)
    seeds = sorted(set(b) & set(c))
    if not seeds:
        raise SystemExit("no common seeds")
    b = [b[s] for s in seeds]
    c = [c[s] for s in seeds]
    d = [y["floor"] - x["floor"] for x, y in zip(b, c)]
    n = len(seeds)
    mb, mc = mean([x["floor"] for x in b]), mean([y["floor"] for y in c])
    md = mean(d)
    sd = statistics.stdev(d) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n else 0.0
    wins = sum(1 for x, y in zip(b, c) if y["won"] and not x["won"])
    losses = sum(1 for x, y in zip(b, c) if x["won"] and not y["won"])
    both = sum(1 for x, y in zip(b, c) if x["won"] and y["won"])
    neither = sum(1 for x, y in zip(b, c) if not x["won"] and not y["won"])
    out = {
        "seeds": n,
        "baseline_floor_mean": mb, "candidate_floor_mean": mc, "paired_floor_delta": md,
        "paired_floor_delta_median": med(d), "paired_floor_delta_se": se,
        "paired_floor_delta_ci95": [md - 1.96 * se, md + 1.96 * se],
        "paired_floor_better": sum(1 for x in d if x > 0),
        "paired_floor_worse": sum(1 for x in d if x < 0),
        "paired_floor_same": sum(1 for x in d if x == 0),
        "baseline_floor_median": med([x["floor"] for x in b]),
        "candidate_floor_median": med([y["floor"] for y in c]),
        "baseline_win": mean([1.0 if x["won"] else 0.0 for x in b]),
        "candidate_win": mean([1.0 if y["won"] else 0.0 for y in c]),
        "paired_win_only_candidate": wins, "paired_win_only_baseline": losses,
        "paired_win_both": both, "paired_win_neither": neither,
        "baseline_act_mean": mean([x["act"] for x in b]),
        "candidate_act_mean": mean([y["act"] for y in c]),
        "baseline_deck_mean": mean([x["deck"] for x in b]),
        "candidate_deck_mean": mean([y["deck"] for y in c]),
        "baseline_turns_mean": mean([x["turns_total"] for x in b]),
        "candidate_turns_mean": mean([y["turns_total"] for y in c]),
        "baseline_fights_mean": mean([x["fights"] for x in b]),
        "candidate_fights_mean": mean([y["fights"] for y in c]),
        "baseline_skip_mean": mean([x["skip"] for x in b if x["skip"] is not None]),
        "candidate_skip_mean": mean([y["skip"] for y in c if y["skip"] is not None]),
    }
    # death act counts and death causes
    for tag, rows in (("baseline", b), ("candidate", c)):
        out[tag + "_act_counts"] = {str(a): sum(1 for r in rows if int(r["act"]) == a) for a in (1, 2, 3, 4)}
        deaths = {}
        for r in rows:
            if not r["won"]:
                k = str(r.get("death") or "?")
                deaths[k] = deaths.get(k, 0) + 1
        out[tag + "_deaths"] = dict(sorted(deaths.items(), key=lambda kv: -kv[1])[:15])
    print(json.dumps(out, indent=1, ensure_ascii=False))
    with open("runs/b1k_paired_summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
