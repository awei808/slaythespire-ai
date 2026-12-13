"""Summarise card-teacher behaviour from an eval.py --episodes-out JSONL.

    python tools/card_teacher_report.py runs/v2_cardteacher_b0.1_2m_behavior/episodes.jsonl

Prints runs, mean floor, skip, upgrades and the all-offer pick rate of the delayed-value target cards.  The
denominator is every reward screen (skips included), matching audit/silent_card_pick_rates_2026-12-11.md.
"""
import argparse
import collections
import json

TARGETS = ["Footwork", "Well-Laid Plans", "Catalyst", "Backflip", "Acrobatics",
           "Prepared", "Tools of the Trade", "Burst", "Tactician", "Grand Finale"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    a = ap.parse_args()
    runs = 0
    floors = []
    upgrades = []
    screens = 0
    skips = 0
    offers = collections.Counter()
    picked = collections.Counter()
    for line in open(a.path, encoding="utf-8"):
        e = json.loads(line)
        runs += 1
        floors.append(float(e.get("floor", 0)))
        up = e.get("upgrades") or []
        upgrades.append(float(len(up)) if isinstance(up, list) else float(up))
        for o in e.get("card_offers") or ():
            screens += 1
            pick = o.get("picked")
            if pick is None:
                skips += 1
            for name in o.get("cards") or ():
                offers[name] += 1
                if name == pick:
                    picked[name] += 1
    print(f"RUNS {runs} MEAN_FLOOR {sum(floors)/max(1,len(floors)):.2f} "
          f"SKIP {skips}/{screens} = {(skips/screens if screens else 0):.4f} "
          f"UPGRADES {sum(upgrades)/max(1,len(upgrades)):.3f}")
    for t in TARGETS:
        n = offers[t]
        print(f"PICK {t} {picked[t]}/{n} = {(picked[t]/n if n else 0):.4f}")


if __name__ == "__main__":
    main()
