"""Paired summary of the --force-cards D experiment (baseline vs forced card picks).

    python pack/force_cards_summary.py runs/eval_D46m_offers/eval_seeds.jsonl \
        runs/eval_D46m_forcecards/eval_seeds.jsonl runs/eval_D46m_forcecards/episodes.jsonl
"""
import collections
import json
import math
import re
import statistics as st
import sys

FORCED = ["Prepared", "Acrobatics", "Tools of the Trade", "Well-Laid Plans", "Footwork", "Catalyst",
          "Backflip", "Blur", "Tactician", "Escape Plan", "Malaise", "Burst", "Piercing Wail",
          "Calculated Gamble", "Reflex", "Concentrate", "Bullet Time", "Dodge and Roll"]
ALIAS = {"underhandedstrike": "sneakystrike", "wraithformv2": "wraithform", "cripplingpoison": "cripplingcloud",
         "venomology": "alchemize", "nightterror": "nightmare"}


def canon(name):
    s = re.sub(r"\+\d*$", "", str(name or ""))
    s = re.sub(r"_(G|R|B|P)$", "", s)
    s = re.sub(r"[^a-z0-9]", "", s.lower())
    return ALIAS.get(s, s)


def load_rows(path):
    return {int(json.loads(l)["seed"]): json.loads(l) for l in open(path, encoding="utf-8") if l.strip()}


def mean(xs):
    return st.mean(xs) if xs else float("nan")


def main():
    base_path, cand_path, ep_path = sys.argv[1], sys.argv[2], sys.argv[3]
    b, c = load_rows(base_path), load_rows(cand_path)
    seeds = sorted(set(b) & set(c))
    d = [c[s]["floor"] - b[s]["floor"] for s in seeds]
    se = st.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
    print(f"seeds {len(seeds)}  floor {mean([b[s]['floor'] for s in seeds]):.3f} -> "
          f"{mean([c[s]['floor'] for s in seeds]):.3f}  delta {mean(d):+.3f} 95% CI "
          f"[{mean(d)-1.96*se:+.3f},{mean(d)+1.96*se:+.3f}]  better/worse/same "
          f"{sum(1 for x in d if x>0)}/{sum(1 for x in d if x<0)}/{sum(1 for x in d if x==0)}")
    for tag, rows in (("baseline", b), ("forced", c)):
        print(f"{tag:<9} act1 deaths {sum(1 for s in seeds if rows[s]['act']==1):4d}  act2+ "
              f"{sum(1 for s in seeds if rows[s]['act']>=2):4d}  skip {mean([rows[s]['skip'] for s in seeds]):.3f}  "
              f"upg {mean([rows[s].get('upgrades',0) for s in seeds]):.2f}  deck {mean([rows[s].get('deck',0) for s in seeds]):.1f}  "
              f"turns {mean([rows[s].get('turns_total',0) for s in seeds]):.1f}  fights {mean([rows[s].get('fights',0) for s in seeds]):.2f}")

    want = {canon(x) for x in FORCED}
    offers = collections.Counter()
    picks = collections.Counter()
    screens = skips = 0
    for line in open(ep_path, encoding="utf-8"):
        e = json.loads(line)
        for co in e.get("card_offers") or []:
            screens += 1
            cards = co.get("cards") or []
            picked = co.get("picked")
            if not picked:
                skips += 1
            else:
                if canon(picked) in want:
                    picks[canon(picked)] += 1
            for x in cards:
                if canon(x) in want:
                    offers[canon(x)] += 1
    print(f"\nforced run: screens {screens}  skip {100*skips/max(screens,1):.1f}%  "
          f"forced-card offers {sum(offers.values())}  picks {sum(picks.values())}")
    for name in FORCED:
        k = canon(name)
        if offers[k]:
            print(f"  {name:<20} offers {offers[k]:5d}  picked {picks[k]:5d}  rate {100*picks[k]/offers[k]:5.1f}%")


if __name__ == "__main__":
    main()
