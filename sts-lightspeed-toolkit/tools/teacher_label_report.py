"""Summarise a card-teacher select dataset produced by tools/collect_card_teacher.py.

    python tools/teacher_label_report.py runs/card_select_teacher_2k

For every target card: how often it is offered, how often the human BC teacher labels it, and the label rate.  Also
prints the teacher skip rate and the distribution of chosen slots.
"""
import argparse
import collections
import json
from pathlib import Path

TARGETS = ["Footwork", "Well-Laid Plans", "Catalyst", "Backflip", "Acrobatics",
           "Prepared", "Tools of the Trade", "Burst", "Tactician", "Grand Finale"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="dataset directory (labels.jsonl)")
    a = ap.parse_args()
    p = Path(a.path) / "labels.jsonl"
    offers = collections.Counter()
    picked = collections.Counter()
    slots = collections.Counter()
    screens = skipped = 0
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        screens += 1
        cards = r.get("cards") or []
        best = (r.get("best") or [None])[0]
        for c in cards:
            offers[c] += 1
        if best is None:
            continue
        slots[int(best)] += 1
        card_slots = r.get("card_slots")
        if card_slots is None:
            all_slots = [int(x) for x in (r.get("slots") or [])]
            card_slots = all_slots[:len(cards)]
        m = dict(zip(card_slots, cards))
        if int(best) in m:
            picked[m[int(best)]] += 1
        else:
            skipped += 1
    print(f"SCREENS {screens} SKIP {skipped}/{screens} = {(skipped/screens if screens else 0):.4f}")
    print("SLOTS " + " ".join(f"{k}:{v}" for k, v in sorted(slots.items())))
    for t in TARGETS:
        n = offers[t]
        print(f"LABEL {t} {picked[t]}/{n} = {(picked[t]/n if n else 0):.4f}")


if __name__ == "__main__":
    main()
