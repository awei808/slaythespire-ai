"""OOC diagnostic: hp10@51M archive vs the current human Silent A20 heart-win reference.

    python pack/ooc_diag.py

The human source is the current post-2020-11-30 dataset, filtered here to its 430 heart wins because this
script compares a winning-human reference. Card preference is conditional on a non-skip reward screen
(average = 1/3 for both sides), so the skip propensity does not leak into the per-card rates. Path counts are
per run that completed the act.
"""
import collections
import json
import re
from pathlib import Path

HUMAN = Path("data/sts_human/final_2020_11_30/human_runs_silent_a20.jsonl")
MODEL = Path("pack/hp10_51m_episodes.jsonl")
ACT_LAST = (16, 33, 50, 10 ** 9)
ROOMS_H = ("M", "E", "R", "$", "?", "T")
ROOMS_M = ("MONSTER", "ELITE", "REST", "SHOP", "EVENT", "TREASURE")


def act_of(floor):
    for k, last in enumerate(ACT_LAST):
        if floor <= last:
            return k + 1
    return 4


def base(name):
    s = str(name or "")
    s = re.sub(r"\+\d*$", "", s)
    s = re.sub(r"_(G|R|B|P)$", "", s)
    return s


def canon(name):
    return re.sub(r"[^a-z0-9]", "", base(name).lower())


def load_human():
    if HUMAN.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in open(HUMAN, encoding="utf-8") if line.strip()]
    else:
        x = json.load(open(HUMAN, encoding="utf-8"))
        records = [{k: x[k][str(i)] for k in x} for i in range(len(x["play_id"]))]
    runs = []
    for r in records:
        if r.get("character_chosen") != "THE_SILENT" or r.get("ascension_level") != 20:
            continue
        if not r.get("victory") or r.get("floor_reached") != 57:
            continue
        if len(r.get("path_taken") or []) != 53 or len(r.get("current_hp_per_floor") or []) != 56:
            continue
        runs.append(r)
    return runs


def load_model():
    runs = []
    for line in open(MODEL, encoding="utf-8"):
        e = json.loads(line)
        if e.get("ascension") != 20 or e.get("character") != "SILENT":
            continue
        if int(e.get("modifier", 0)) != 0 or e.get("start_cards") or e.get("start_thin"):
            continue
        runs.append(e)
    return runs


def stats(runs, is_human):
    out = {"runs": 0, "screens": 0, "skips": 0, "picks": 0,
           "offers": collections.Counter(), "card_picks": collections.Counter(),
           "pick_share": collections.Counter(),
           "smith": collections.Counter(), "other_up": collections.Counter(),
           "removed": collections.Counter(), "added": collections.Counter(),
           "rest": 0, "potions": 0, "rooms": collections.Counter(),
           "act_runs": collections.Counter()}
    for r in runs:
        out["runs"] += 1
        act = int(r.get("act") or 4)
        for a in range(1, act):
            out["act_runs"][a] += 1
        if is_human:
            choices = r.get("card_choices") or []
            for c in choices:
                picked = c.get("picked")
                if picked in ("SKIP", "Singing Bowl"):
                    picked = None
                cards = [base(x) for x in (c.get("not_picked") or []) if x]
                if picked:
                    cards.append(base(picked))
                out["screens"] += 1
                if picked:
                    out["picks"] += 1
                    out["pick_share"][canon(picked)] += 1
                    out["card_picks"][canon(picked)] += 1
                else:
                    out["skips"] += 1
                if picked:
                    for x in cards:
                        out["offers"][canon(x)] += 1
            for c in r.get("campfire_choices") or []:
                key = str(c.get("key") or "")
                if key == "SMITH":
                    out["smith"][canon(c.get("data"))] += 1
                elif key == "REST":
                    out["rest"] += 1
            for name in r.get("items_purged") or []:
                out["removed"][canon(name)] += 1
            for name in r.get("items_purchased") or []:
                out["added"][canon(name)] += 1
            for i, code in enumerate(r.get("path_per_floor") or []):
                if code and act_of(i + 1) < act:
                    out["rooms"][(act_of(i + 1), code)] += 1
            out["potions"] += len(r.get("potions_floor_usage") or [])
        else:
            choices = r.get("card_offers") or []
            for c in choices:
                picked = c.get("picked")
                cards = [base(x) for x in (c.get("cards") or []) if x]
                out["screens"] += 1
                if picked:
                    out["picks"] += 1
                    out["pick_share"][canon(picked)] += 1
                    out["card_picks"][canon(picked)] += 1
                else:
                    out["skips"] += 1
                if picked:
                    for x in cards:
                        out["offers"][canon(x)] += 1
            for u in r.get("upgrades") or []:
                if u.get("source") == "rest":
                    out["smith"][canon(u.get("card"))] += 1
                else:
                    out["other_up"][canon(u.get("card"))] += 1
            for z in r.get("cards_removed") or []:
                if isinstance(z, dict):
                    out["removed"][canon(z.get("card"))] += 1
                else:
                    out["removed"][canon(z)] += 1
            for f in r.get("path") or []:
                if f.get("room") == "REST":
                    out["rest"] += 1
                fa = int(f.get("act") or 1)
                if f.get("room") and fa < act:
                    out["rooms"][(fa, f["room"])] += 1
            out["potions"] += int(r.get("potions_used") or 0)
    return out


def gaps(h, m, min_offers=10, top=40):
    rows = []
    for k, ho in h["offers"].items():
        mo = m["offers"].get(k, 0)
        if ho < min_offers or mo < min_offers:
            continue
        hr = h["card_picks"].get(k, 0) / ho
        mr = m["card_picks"].get(k, 0) / mo
        rows.append((k, ho, hr, mo, mr, mr - hr))
    rows.sort(key=lambda r: -abs(r[5]))
    return rows[:top]


def main():
    human, model = load_human(), load_model()
    h, m = stats(human, True), stats(model, False)
    print(f"human Silent A20 heart wins {len(human)}   model real A20 runs {len(model)}")
    print(f"\nskip: human {100*h['skips']/h['screens']:.1f}% ({h['skips']}/{h['screens']})   "
          f"model {100*m['skips']/m['screens']:.1f}% ({m['skips']}/{m['screens']})")
    print(f"screens/run {h['screens']/h['runs']:.2f} vs {m['screens']/m['runs']:.2f}; "
          f"picks/run {h['picks']/h['runs']:.2f} vs {m['picks']/m['runs']:.2f}")

    print("\n=== card preference (non-skip screens; gap = model - human) ===")
    print(f"{'card':<26} {'h_off':>6} {'h_pick':>7} {'m_off':>6} {'m_pick':>7} {'gap':>7}")
    for k, ho, hr, mo, mr, g in gaps(h, m):
        print(f"{k:<26} {ho:>6} {100*hr:>6.1f}% {mo:>6} {100*mr:>6.1f}% {100*g:>+6.1f}%")

    print("\n=== pick share (fraction of all picks) ===")
    htop = [(k, v / h["picks"]) for k, v in h["pick_share"].most_common(12)]
    mtop = [(k, v / m["picks"]) for k, v in m["pick_share"].most_common(12)]
    print("human:", ", ".join(f"{k} {100*v:.0f}%" for k, v in htop))
    print("model:", ", ".join(f"{k} {100*v:.0f}%" for k, v in mtop))

    hs, ms = sum(h["smith"].values()), sum(m["smith"].values())
    print("\n=== campfire ===")
    print(f"smith/run {hs/h['runs']:.2f} vs {ms/m['runs']:.2f}; rest/run {h['rest']/h['runs']:.2f} vs {m['rest']/m['runs']:.2f}; "
          f"smith share {100*hs/max(hs+h['rest'],1):.0f}% vs {100*ms/max(ms+m['rest'],1):.0f}%")
    print("human smith targets:", ", ".join(f"{k} {100*v/max(hs,1):.0f}%" for k, v in h["smith"].most_common(10)))
    print("model smith targets:", ", ".join(f"{k} {100*v/max(ms,1):.0f}%" for k, v in m["smith"].most_common(10)))
    print("model other upgrades (event/neow/reward/etc):",
          ", ".join(f"{k} {v/m['runs']:.2f}/run" for k, v in m["other_up"].most_common(6)))

    print("\n=== removals ===")
    print(f"removed/run {sum(h['removed'].values())/h['runs']:.2f} vs {sum(m['removed'].values())/m['runs']:.2f}")
    print("human:", ", ".join(f"{k} {v/h['runs']:.2f}" for k, v in h["removed"].most_common(6)))
    print("model:", ", ".join(f"{k} {v/m['runs']:.2f}" for k, v in m["removed"].most_common(6)))

    print("\n=== path per run that completed the act ===")
    for act in (1, 2):
        hn = h["act_runs"][act] or 1
        mn = m["act_runs"][act] or 1
        hrow = {r: h["rooms"][(act, r)] / hn for r in ROOMS_H}
        mrow = {r: m["rooms"][(act, r)] / mn for r in ROOMS_M}
        print(f"act{act} (n {hn} vs {mn}) human M {hrow['M']:.2f} E {hrow['E']:.2f} R {hrow['R']:.2f} "
              f"$ {hrow['$']:.2f} ? {hrow['?']:.2f} T {hrow['T']:.2f} | "
              f"model M {mrow['MONSTER']:.2f} E {mrow['ELITE']:.2f} R {mrow['REST']:.2f} "
              f"$ {mrow['SHOP']:.2f} ? {mrow['EVENT']:.2f} T {mrow['TREASURE']:.2f}")

    print("\n=== potions per run (per floor) ===")
    print(f"human {h['potions']/h['runs']:.2f} ({h['potions']/h['runs']/57:.3f}/floor)   "
          f"model {m['potions']/m['runs']:.2f} ({m['potions']/m['runs']/(sum(e['floor'] for e in model)/len(model)):.3f}/floor)")

    out = {"human_runs": len(human), "model_runs": len(model),
           "human": {k: ({str(kk): vv for kk, vv in v.items()} if isinstance(v, collections.Counter) else v) for k, v in h.items()},
           "model": {k: ({str(kk): vv for kk, vv in v.items()} if isinstance(v, collections.Counter) else v) for k, v in m.items()},
           "card_gaps": [{"card": k, "h_offers": a, "h_rate": b, "m_offers": c, "m_rate": d, "gap": e}
                         for k, a, b, c, d, e in gaps(h, m, top=80)]}
    Path("pack/ooc_diag.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
