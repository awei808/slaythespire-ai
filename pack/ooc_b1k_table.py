"""One table for the campfire/card-prior B1k A/B, paired against the 46M B1k baseline.

    python pack/ooc_b1k_table.py
"""
import json
import math
import statistics as st

BASE = "pack/eval_B1k_46m.jsonl"
VARIANTS = [
    ("ooc50", "pack/eval_B1k_ooc50.jsonl"),
    ("ooc35", "pack/eval_B1k_ooc35.jsonl"),
    ("ooc35cards", "pack/eval_B1k_ooc35cards.jsonl"),
]


def load(path):
    return {int(json.loads(l)["seed"]): json.loads(l) for l in open(path, encoding="utf-8") if l.strip()}


def mean(xs):
    return st.mean(xs) if xs else float("nan")


def ci95(d):
    if len(d) < 2:
        return (float("nan"), float("nan"))
    se = st.stdev(d) / math.sqrt(len(d))
    return (mean(d) - 1.96 * se, mean(d) + 1.96 * se)


def main():
    b = load(BASE)
    print(f"{'variant':<12} {'floor':>6} {'delta':>7} {'95% CI':>20} {'better/worse':>12} "
          f"{'skip':>6} {'upg':>5} {'deck':>5} {'act1 deaths':>11} {'act2+':>6}")
    for name, path in VARIANTS:
        c = load(path)
        seeds = sorted(set(b) & set(c))
        if not seeds:
            print(f"{name:<12} no common seeds")
            continue
        d = [c[s]["floor"] - b[s]["floor"] for s in seeds]
        lo, hi = ci95(d)
        print(f"{name:<12} {mean([c[s]['floor'] for s in seeds]):>6.2f} {mean(d):>+7.3f} "
              f"[{lo:>+6.2f},{hi:>+6.2f}] "
              f"{sum(1 for x in d if x > 0):>5}/{sum(1 for x in d if x < 0):<5} "
              f"{mean([c[s]['skip'] for s in seeds if c[s].get('skip') is not None]):>6.3f} "
              f"{mean([c[s].get('upgrades', 0) for s in seeds]):>5.2f} "
              f"{mean([c[s].get('deck', 0) for s in seeds]):>5.1f} "
              f"{sum(1 for s in seeds if c[s]['act'] == 1):>11} "
              f"{sum(1 for s in seeds if c[s]['act'] >= 2):>6}")


if __name__ == "__main__":
    main()
