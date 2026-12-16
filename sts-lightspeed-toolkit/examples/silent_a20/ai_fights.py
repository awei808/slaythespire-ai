"""Build combat scenarios from the agent's own full-run episodes, with a human per-encounter cost target.

Human scenario states are late-game decks (the 1,557 wins are all heart wins); a policy fine-tuned on them
does not transfer to the weak act-1 decks the full-run agent actually has.  This script takes the agent's own
recorded fights (episodes.jsonl) and reconstructs the exact pre-fight deck/relics, then attaches the human
average hp fraction for the same encounter and act.  It needs no human deck reconstruction.

    python examples/silent_a20/ai_fights.py --episodes runs/silent_a20_human/episodes.jsonl \
        --out data/sts_human/final_2020_11_30/ai_fights_a20.jsonl
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "bindings"))
from human_fights import CARD, ENCOUNTER, MAX_RELICS, ROOM, card_of as _human_card_of, load_runs, norm, relic_of  # noqa: E402
from sts_rl import native  # noqa: E402


def card_of(name):
    """Resolve AI episode card names; display-name Strike/Defend are Silent's *_G variants."""
    raw = str(name or "")
    base = re.sub(r"\+\d*$", "", raw)
    if base in ("Strike", "Defend"):
        return CARD.get(norm(base + "_G")), int(bool(re.search(r"\+\d*$", raw)))
    return _human_card_of(name)


def human_reference(path):
    """(encounter, act) -> mean damage / max_hp; and act averages.

    ``path`` may be the old columnar export or the post-2020-11-30 cleaned JSONL.
    """
    by = defaultdict(list)
    act_all = defaultdict(list)
    for run in load_runs(path):
        if run.get("character_chosen") != "THE_SILENT" or not run.get("victory"):
            continue
        if run.get("ascension_level") != 20 or run.get("floor_reached") != 57:
            continue
        mh = run.get("max_hp_per_floor") or []
        for d in run.get("damage_taken") or []:
            f = int(d["floor"])
            act = 1 if f <= 17 else 2 if f <= 34 else 3 if f <= 52 else 4
            m = int(mh[f - 2]) if 2 <= f <= len(mh) + 1 else int(mh[0]) if mh else 0
            if m <= 0:
                continue
            frac = max(0.0, min(1.0, float(d.get("damage", 0)) / m))
            by[(norm(d["enemies"]), act)].append(frac)
            act_all[act].append(frac)
    out = {k: sum(v) / len(v) for k, v in by.items() if len(v) >= 10}
    out_act = {k: sum(v) / len(v) for k, v in act_all.items()}
    return out, out_act


def deck_at(ep, floor):
    deck = []
    for name in ep.get("deck") or []:
        cid, up = card_of(name)
        if cid is None:
            return None
        deck.append((cid, up))
    # undo additions/upgrades/removals after the fight
    for z in ep.get("cards_added") or []:
        if float(z.get("floor", 0) or 0) < floor:
            continue
        cid, up = card_of(z.get("card"))
        if cid is None:
            return None
        for want in (1 if z.get("upgraded") else up, 0):
            for i, (c, u) in enumerate(deck):
                if c == cid and u == want:
                    deck.pop(i)
                    break
            else:
                continue
            break
        else:
            return None
    for z in ep.get("cards_removed") or []:
        if float(z.get("floor", 0) or 0) >= floor:
            cid, up = card_of(z.get("card"))
            if cid is None:
                return None
            deck.append((cid, 1 if z.get("upgraded") else 0))
    for z in ep.get("upgrades") or []:
        if float(z.get("floor", 0) or 0) < floor:
            continue
        cid, _ = card_of(z.get("card"))
        if cid is None:
            return None
        for i, (c, u) in enumerate(deck):
            if c == cid and u:
                deck[i] = (c, 0)
                break
        else:
            return None
    return deck


def relics_at(ep, floor):
    out = []
    for name in ep.get("relics") or []:
        rid = relic_of(name)
        if rid is None:
            return None
        out.append(rid)
    for z in ep.get("relics_gained") or []:
        if float(z.get("floor", 0) or 0) >= floor:
            rid = relic_of(z.get("relic"))
            if rid is None:
                return None
            while rid in out:
                out.remove(rid)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default=str(HERE.parents[1] / "runs" / "silent_a20_human" / "episodes.jsonl"))
    ap.add_argument("--human", default=str(HERE.parents[2] / "data" / "sts_human" / "final_2020_11_30" / "human_runs_silent_a20.jsonl"))
    ap.add_argument("--out", default=str(HERE.parents[2] / "data" / "sts_human" / "final_2020_11_30" / "ai_fights_a20.jsonl"))
    ap.add_argument("--max-fights", type=int, default=0)
    a = ap.parse_args()
    href, hact = human_reference(a.human)
    print(f"human reference keys {len(href)} acts {hact}", flush=True)
    rows, dropped = [], defaultdict(int)
    for line in open(a.episodes, encoding="utf-8"):
        ep = json.loads(line)
        if (ep.get("start_cards") or ep.get("start_thin") or int(ep.get("modifier", 0)) != 0
                or ep.get("ascension") != 20):
            dropped["not_real_a20"] += 1
            continue
        for f in ep.get("path") or []:
            if not f.get("fought"):
                continue
            room = f.get("room")
            if room not in ("MONSTER", "ELITE", "BOSS"):
                dropped["room"] += 1
                continue
            enc = ENCOUNTER.get(norm(f.get("encounter")))
            if enc is None or enc == 0:
                dropped["encounter"] += 1
                continue
            floor = int(f.get("floor", 0))
            if floor <= 0:
                dropped["floor"] += 1
                continue
            deck = deck_at(ep, floor)
            if deck is None or not 10 <= len(deck) <= 80:
                dropped["deck"] += 1
                continue
            relics = relics_at(ep, floor)
            # Relic id 0 is Akabeko, a valid relic; Env.h allows 40 relics.
            if relics is None or any(r < 0 for r in relics) or len(relics) > MAX_RELICS:
                dropped["relic"] += 1
                continue
            hp, mh = int(f.get("hp_before", 0)), int(f.get("max_hp", 0))
            if hp <= 0 or mh <= 0 or hp > mh or mh > 150:
                dropped["hp"] += 1
                continue
            act = int(f.get("act", 1))
            ref = href.get((norm(f.get("encounter")), act), hact.get(act, 0.15))
            seed = (int(ep.get("seed", 0)) ^ (floor * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)
            rows.append({"run": int(ep.get("index", 0)), "run_seed": int(ep["seed"]), "seed": seed, "floor": floor, "act": act,
                         "room": ROOM["MONSTER"] if room == "MONSTER" else ROOM["ELITE"] if room == "ELITE" else ROOM["BOSS"],
                         "encounter": enc, "hp": hp, "max_hp": mh, "gold": 0, "character": "SILENT",
                         "deck": [[c, u] for c, u in deck], "relics": [[r, 0] for r in relics], "potions": [],
                         "human_damage": ref * mh, "human_hp_loss": ref * mh, "human_turns": 0.0,
                         "human_potions": 0, "source": "ai"})
            if a.max_fights and len(rows) >= a.max_fights:
                break
        if a.max_fights and len(rows) >= a.max_fights:
            break
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    print(f"fights {len(rows)} -> {a.out} dropped {dict(dropped)}", flush=True)
    print("by act", Counter(r["act"] for r in rows), "encounters", len({r["encounter"] for r in rows}), flush=True)


if __name__ == "__main__":
    main()
