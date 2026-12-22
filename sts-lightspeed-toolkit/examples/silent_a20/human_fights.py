"""Build combat scenarios from post-2020-11-30 human Silent A20 runs.

The human records have no combat actions, but they do have, per fight: the encounter, damage, turns and
the floors where potions were used, plus the final deck/relics and every logged acquisition.  This script
reconstructs the state *before* each fight (reverse-applying later card events) and writes one JSON line per
fight for ``train_combat.py``.

    python examples/silent_a20/human_fights.py --data D:/slaythespire-ai/data/sts_human/final_2020_11_30/human_runs_silent_a20.jsonl \
        --out D:/slaythespire-ai/data/sts_human/final_2020_11_30/fights_silent_a20.jsonl --all-outcomes --report

Reconstruction is deliberately conservative: a fight is skipped when a later event/transform/boss relic makes
the pre-fight deck ambiguous, when a card/relic/potion name has no simulator id, or when the record is an event
fight.  ``--report`` prints how many fights survive and why the rest were dropped.
"""
import argparse
import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "bindings"))
from sts_rl import native  # noqa: E402

CARD_NAMES, CARD_IDS = native.CARD_NAMES, native.CARD_IDS
RELIC_NAMES, POTION_NAMES = native.RELIC_NAMES, native.POTION_NAMES
ENCOUNTER_NAMES = native.ENCOUNTER_NAMES
ROOM = {name: i for i, name in enumerate(native.ROOM_NAMES)}
SILENT_START = {"Ring of the Snake"}
# A card reward skipped while holding Singing Bowl is logged as the relic name, not "SKIP".
SKIP_PICKS = {"", "SKIP", "NONE", None, "Singing Bowl"}


def norm(s):
    s = str(s).lower().replace("+", " ").replace("'", "").replace("-", " ").replace("_", " ")
    return re.sub(r"[^a-z0-9]+", "", s)


def card_table():
    """Resolve internal IDs and only unambiguous display names to raw card ids."""
    tab = {}
    aliases = {}
    for i, (disp, ident) in enumerate(zip(CARD_NAMES, CARD_IDS)):
        if ident:
            tab[norm(ident)] = i
        for key in (disp, ident):
            if key:
                aliases.setdefault(norm(key), set()).add(i)
    for key, ids in aliases.items():
        if len(ids) == 1:
            tab[key] = next(iter(ids))
    return tab


MAX_RELICS = 40

CARD = card_table()
RELIC = {norm(n): i for i, n in enumerate(RELIC_NAMES)}
POTION = {norm(n): i for i, n in enumerate(POTION_NAMES)}
RELIC_ALIASES = {
    "NeowsBlessing": "Neows Lament", "Snake Skull": "Snecko Skull", "Paper Crane": "Paper Krane",
    "Toxic Egg 2": "Toxic Egg", "Frozen Egg 2": "Frozen Egg", "Molten Egg 2": "Molten Egg",
    "Boot": "The Boot", "WingedGreaves": "Wing Boots", "Sling": "Sling Of Courage",
    "CultistMask": "Cultist Headpiece", "GremlinMask": "Gremlin Visage",
    "NlothsMask": "Nloths Hungry Face",
    # The game's run-history uses internal IDs for these three; the simulator table uses display names.
    "Yang": "Duality", "Cables": "Goldplated Cables", "Paper Frog": "Paper Phrog",
    "GoldPlatedCables": "Goldplated Cables", "PaperPhrog": "Paper Phrog",
}
for a, b in RELIC_ALIASES.items():
    RELIC[norm(a)] = RELIC[norm(b)]
POTION_ALIASES = {"GamblersBrew": "Gamblers Brew", "SteroidPotion": "Flex Potion", "LiquidBronze": "Liquid Bronze",
                  "EssenceOfSteel": "Essence Of Steel", "EssenceOfDarkness": "Essence Of Darkness",
                  "BlessingOfTheForge": "Blessing Of The Forge", "BottledMiracle": "Bottled Miracle"}
for a, b in POTION_ALIASES.items():
    if norm(b) in POTION:
        POTION[norm(a)] = POTION[norm(b)]
ENCOUNTER = {norm(n): i for i, n in enumerate(ENCOUNTER_NAMES)}
ENCOUNTER_ALIASES = {
    "2 Louse": "Two Louse", "3 Louse": "Three Louse", "2 Thieves": "Two Thieves", "3 Byrds": "Three Byrds",
    "3 Sentries": "Three Sentries", "3 Darklings": "Three Darklings", "3 Shapes": "Three Shapes",
    "4 Shapes": "Four Shapes", "3 Cultists": "Three Cultist", "2 Fungi Beasts": "Two Fungi Beasts",
    "Sphere and 2 Shapes": "Sphere And Two Shapes", "2 Orb Walkers": "Orb Walker",
    "Masked Bandits": "MASKED_BANDITS_EVENT", "Colosseum Slavers": "COLOSSEUM_EVENT_SLAVERS",
    "Colosseum Nobs": "COLOSSEUM_EVENT_NOBS", "The Mushroom Lair": "MUSHROOMS_EVENT",
    "Mind Bloom Boss Battle": "AUTOMATON",
}
for a, b in ENCOUNTER_ALIASES.items():
    if norm(b) in ENCOUNTER:
        ENCOUNTER[norm(a)] = ENCOUNTER[norm(b)]


def base_card(name):
    return re.sub(r"\+\d*$", "", str(name or ""))


def card_of(name):
    n = str(name or "")
    up = bool(re.search(r"\+\d*$", n))
    return CARD.get(norm(base_card(n))), int(up)


def relic_of(name):
    return RELIC.get(norm(name))


def bot_of(name):
    return POTION.get(norm(name))


def load_runs(path):
    """Load the current per-run JSON/JSONL files and retain all records; callers choose the outcome filter.

    Legacy ``A20runs.json`` is still accepted for historical compatibility and is filtered to the Silent A20
    heart wins used by the original pipeline. The current default source is the post-2020-11-30 JSONL, where
    losses are retained when ``--all-outcomes`` is supplied.
    """
    p = Path(path)
    if p.suffix.lower() in (".jsonl", ".jsonl.gz"):
        runs = []
        opener = gzip.open if p.suffix.lower().endswith(".gz") else open
        with opener(p, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    runs.append(json.loads(line))
        return runs
    if p.is_dir() or p.suffix.lower() == ".run":
        files = sorted(p.glob("*.run")) if p.is_dir() else [p]
        runs = []
        for f in files:
            with open(f, encoding="utf-8") as fh:
                d = json.load(fh)
            if isinstance(d, dict):
                runs.append(d)
        return runs
    x = json.load(open(p, encoding="utf-8"))
    runs = []
    for i in range(len(x["play_id"])):
        if x["character_chosen"][str(i)] != "THE_SILENT" or not x["victory"][str(i)]:
            continue
        if x["ascension_level"][str(i)] != 20 or x["floor_reached"][str(i)] != 57:
            continue
        if len(x["path_taken"][str(i)]) != 53 or len(x["current_hp_per_floor"][str(i)]) != 56:
            continue
        runs.append({k: x[k][str(i)] for k in x})
    return runs


def room_of(run, floor):
    # path_per_floor is aligned with the floor number (path_taken omits boss-treasure floors).
    path = run.get("path_per_floor") or []
    if 1 <= floor <= len(path):
        r = path[floor - 1]
        if r == "M":
            return ROOM["MONSTER"]
        if r == "E":
            return ROOM["ELITE"]
        if r == "B":
            return ROOM["BOSS"]
    path = run.get("path_taken") or []
    if 1 <= floor <= len(path):
        r = path[floor - 1]
        if r in ("M", "E", "BOSS"):
            return ROOM["MONSTER"] if r == "M" else ROOM["ELITE"] if r == "E" else ROOM["BOSS"]
    return None


def remove_one(deck, cid, up):
    for want in (up, 1 - up):
        for i, (c, u) in enumerate(deck):
            if c == cid and u == want:
                deck.pop(i)
                return True
    return False


def down_one(deck, cid):
    for i, (c, u) in enumerate(deck):
        if c == cid and u:
            deck[i] = (c, 0)
            return True
    return False


def deck_at(run, floor):
    """The deck immediately before floor's fight, or None when a later event makes it ambiguous."""
    deck = []
    for name in run.get("master_deck") or []:
        cid, up = card_of(name)
        if cid is None:
            return None
        deck.append((cid, up))

    # events after the fight; reverse them from the final deck
    for c in run.get("card_choices") or []:
        if float(c.get("floor", 0) or 0) > floor and c.get("picked") not in SKIP_PICKS:
            cid, up = card_of(c["picked"])
            if cid is None or not remove_one(deck, cid, up):
                return None
    for f, item in zip(run.get("item_purchase_floors") or [], run.get("items_purchased") or []):
        if float(f or 0) <= floor:
            continue
        cid, up = card_of(item)
        if cid is not None:                       # a purchased relic/potion is not a deck card
            if not remove_one(deck, cid, up):
                return None
    for f, item in zip(run.get("items_purged_floors") or [], run.get("items_purged") or []):
        if float(f or 0) > floor:
            cid, _ = card_of(item)
            if cid is None:
                return None
            deck.append((cid, 0))                  # an upgrade after the removal is not recoverable here
    for e in run.get("event_choices") or []:
        f = float(e.get("floor", 0) or 0)
        if f <= floor:
            continue
        if e.get("cards_transformed"):
            return None                            # the original of a transform is not recorded
        for name in e.get("cards_obtained") or []:
            cid, up = card_of(name)
            if cid is None or not remove_one(deck, cid, up):
                return None
        for name in e.get("cards_removed") or []:
            cid, _ = card_of(name)
            if cid is None:
                return None
            deck.append((cid, 0))
        for name in e.get("cards_upgraded") or []:
            cid, _ = card_of(name)
            if cid is None or not down_one(deck, cid):
                return None
    for c in run.get("campfire_choices") or []:
        if float(c.get("floor", 0) or 0) <= floor or c.get("key") != "SMITH":
            continue
        cid, _ = card_of(c.get("data"))
        if cid is None or not down_one(deck, cid):
            return None
    # boss relics that change cards (their choices are not logged per card)
    for k, br in enumerate(run.get("boss_relics") or []):
        boss_floor = 17 + 17 * k
        if boss_floor > floor and br.get("picked") in ("Astrolabe", "Empty Cage", "Pandora's Box"):
            return None
    return deck


def relic_state(run, floor, *, include_floor=False, strict=False):
    """Canonical relic names held before ``floor`` or after its gains/losses when inclusive."""
    held = []
    unresolved = False

    def canonical(name):
        rid = relic_of(name) if isinstance(name, str) else None
        return RELIC_NAMES[rid] if rid is not None else None

    def gain(name):
        nonlocal unresolved
        name = canonical(name)
        if name is None:
            unresolved = True
            return
        if name == canonical("Ring of the Serpent"):
            snake = canonical("Ring of the Snake")
            if snake in held:
                held.remove(snake)
        if name not in held:
            held.append(name)

    # obtain_stats[0] records the starting relics with value 0, including Neow swaps and
    # floor-0 relics such as those granted by Calling Bell. Never infer these from final order.
    obtain_stats = (run.get("relic_stats") or {}).get("obtain_stats") or []
    bonus = run.get("neow_bonus") or ""
    has_initial_stats = bool(obtain_stats and isinstance(obtain_stats[0], dict))
    if has_initial_stats:
        for name, at in obtain_stats[0].items():
            try:
                initial = float(at) == 0
            except (TypeError, ValueError):
                initial = False
            if initial:
                gain(name)
    else:
        if bonus != "BOSS_RELIC":
            gain("Ring of the Snake")
        if bonus == "THREE_ENEMY_KILL":
            gain("Neows Lament")

    # When obtain_stats is missing, recover only final relics with no logged acquisition.
    # This is an unordered set difference, never a guess based on final relic order.
    if not has_initial_stats:
        logged = set()
        for z in run.get("relics_obtained") or []:
            name = canonical(z.get("key"))
            if name is not None:
                logged.add(name)
        for event in run.get("event_choices") or []:
            logged.update(name for name in (canonical(x) for x in (event.get("relics_obtained") or []))
                          if name is not None)
        for name in (canonical(x) for x in (run.get("items_purchased") or [])):
            if name is not None:
                logged.add(name)
        for z in run.get("boss_relics") or []:
            name = canonical(z.get("picked"))
            if name is not None:
                logged.add(name)
        final = {canonical(x) for x in (run.get("relics") or [])}
        for name in sorted(final - logged - {None}):
            gain(name)

    timeline = []
    order = 0

    def add(at, action, names):
        nonlocal order, unresolved
        try:
            at = float(at or 0)
        except (TypeError, ValueError):
            at = 0.0
        included = at <= floor if include_floor else at < floor
        for name in names or []:
            normalized = canonical(name)
            if normalized is None:
                unresolved |= strict and included
                continue
            timeline.append((at, order, action, normalized))
            order += 1

    for z in run.get("relics_obtained") or []:
        add(z.get("floor"), "gain", [z.get("key")])
    for event in run.get("event_choices") or []:
        at = event.get("floor")
        add(at, "gain", event.get("relics_obtained"))
        add(at, "lose", event.get("relics_lost"))
    for at, name in zip(run.get("item_purchase_floors") or [], run.get("items_purchased") or []):
        if relic_of(name) is not None:
            add(at, "gain", [name])
        elif card_of(name)[0] is None and bot_of(name) is None:
            try:
                purchased = float(at or 0)
            except (TypeError, ValueError):
                purchased = 0.0
            unresolved |= strict and (purchased <= floor if include_floor else purchased < floor)
    for i, z in enumerate(run.get("boss_relics") or []):
        if z.get("picked"):
            add(17 + 17 * i, "gain", [z["picked"]])

    for at, _, action, name in sorted(timeline):
        if at > floor or (not include_floor and at >= floor):
            break
        if action == "gain":
            gain(name)
        elif name in held:
            held.remove(name)
    if bonus == "BOSS_RELIC":
        snake = canonical("Ring of the Snake")
        if snake in held:
            held.remove(snake)
    return None if strict and unresolved else held


def relics_at(run, floor):
    """Raw relic IDs held before the fight on ``floor``; 0 (Akabeko) is valid."""
    names = relic_state(run, floor, strict=True)
    if names is None:
        return None
    return [rid for name in names if (rid := relic_of(name)) is not None]


def potions_at(run, floor):
    inv = []
    for z in run.get("potions_obtained") or []:
        if float(z.get("floor", 0) or 0) < floor:
            pid = bot_of(z.get("key"))
            if pid is None:
                return None
            if len(inv) < 2:
                inv.append(pid)
    for f in run.get("potions_floor_usage") or []:
        if float(f or 0) < floor and inv:
            inv.pop()
    return inv


def fights(run, run_index, dropped):
    hp = run.get("current_hp_per_floor") or []
    mh = run.get("max_hp_per_floor") or []
    gold = run.get("gold_per_floor") or []
    dmg = run.get("damage_taken") or []
    by_floor = Counter(int(d["floor"]) for d in dmg)
    out = []
    for d in dmg:
        floor = int(d["floor"])
        act = 1 if floor <= 17 else 2 if floor <= 34 else 3 if floor <= 52 else 4
        if by_floor[floor] != 1 or floor < 1 or floor - 2 >= len(hp):
            dropped["multi_or_floor"] += 1
            continue
        room = room_of(run, floor)
        if room is None:
            dropped["not_combat_room"] += 1
            continue
        enc = ENCOUNTER.get(norm(d.get("enemies")))
        if enc is None or enc == 0:
            dropped["encounter"] += 1
            continue
        deck = deck_at(run, floor)
        if deck is None:
            dropped["deck_ambiguous"] += 1
            continue
        relics = relics_at(run, floor)
        # Relic id 0 is Akabeko, a valid relic.  The simulator's Env.h allows 40 relics.
        if relics is None or any(r < 0 for r in relics) or len(relics) > MAX_RELICS:
            dropped["relic_name"] += 1
            continue
        if not 10 <= len(deck) <= 80:
            dropped["deck_size"] += 1
            continue
        potions = potions_at(run, floor)
        if potions is None:
            dropped["potion_name"] += 1
            continue
        if floor == 1:
            # floor 1 has no previous row; the pre-fight state is after Neow, before the first combat
            hp_before = int(hp[0] + d.get("damage", 0))
            max_hp = int(mh[0])
        else:
            hp_before = int(hp[floor - 2])
            max_hp = int(mh[floor - 2])
        if hp_before <= 0 or max_hp <= 0 or hp_before > max_hp or max_hp > 150:
            dropped["hp"] += 1
            continue
        before_gold = int(gold[floor - 2]) if floor >= 2 and floor - 2 < len(gold) else 0
        hp_after = int(hp[floor - 1]) if floor - 1 < len(hp) else 0
        pcount = sum(1 for x in run.get("potions_floor_usage") or [] if int(x) == floor)
        out.append({
            "run": int(run.get("_run_index", run_index)),
            "run_seed": int(run.get("seed_played") or 0) & ((1 << 64) - 1),
            "seed": (int(run.get("seed_played") or 0) ^ (floor * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1),
            "floor": floor, "act": act, "room": room, "encounter": enc,
            "hp": hp_before, "max_hp": max_hp, "gold": before_gold, "character": "SILENT",
            "deck": [[c, u] for c, u in deck], "relics": [[r, 0] for r in relics], "potions": potions,
            "human_damage": float(d.get("damage", 0)), "human_hp_loss": max(0, hp_before - hp_after),
            "human_turns": float(d.get("turns", 0)), "human_potions": pcount,
            "source": "human", "human_source": run.get("_source", ""),
            "build_version": run.get("build_version", ""),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE.parents[2] / "data" / "sts_human" / "final_2020_11_30" / "human_runs_silent_a20.jsonl"))
    ap.add_argument("--out", default=str(HERE.parents[2] / "data" / "sts_human" / "final_2020_11_30" / "fights_silent_a20.jsonl"))
    ap.add_argument("--max-runs", type=int, default=0)
    ap.add_argument("--all-outcomes", action="store_true",
                    help="keep losses and non-heart runs (new .run files only)")
    ap.add_argument("--all-ascensions", action="store_true",
                    help="do not require ascension 20 (new .run files only)")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    runs = load_runs(a.data)
    if not a.all_outcomes:
        runs = [r for r in runs if r.get("character_chosen") == "THE_SILENT" and r.get("victory")]
    if not a.all_ascensions:
        runs = [r for r in runs if r.get("ascension_level") == 20]
    if not a.all_outcomes:
        runs = [r for r in runs if r.get("floor_reached") == 57]
    if a.max_runs:
        runs = runs[:a.max_runs]
    dropped = Counter()
    rows = []
    for i, run in enumerate(runs):
        rows += fights(run, i, dropped)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"runs {len(runs)} fights {len(rows)} -> {a.out}", flush=True)
    if a.report:
        print("dropped", dropped, flush=True)
        print("by act", Counter(r["act"] for r in rows), flush=True)
        print("by encounter top", Counter(r["encounter"] for r in rows).most_common(10), flush=True)


if __name__ == "__main__":
    main()
