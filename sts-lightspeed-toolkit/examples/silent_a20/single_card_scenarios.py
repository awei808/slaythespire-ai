"""Generate single-card / single-relic combat scenarios for step 1 (special-effect curriculum).

    python examples/silent_a20/single_card_scenarios.py --out ../data/sts_human/synthetic_single_card_relic.jsonl

Each scenario is a fight with a small deck built around one card (two copies) or one relic, so the effect is actually
drawn and used.  The file matches combat_env.load_scenarios: seed, ascension, floor, act, hp, max_hp, gold, character,
room, encounter, deck [[id, upgraded], ...], relics [[id, data], ...], potions [], human_hp_loss, human_potions.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "bindings"))
from sts_rl import native  # noqa: E402

# start_combat serializes the raw simulator id: CARD_NAMES/RELIC_NAMES are indexed by that raw id
# (CARD_NAMES[0] is INVALID, RELIC_NAMES[0] is Akabeko).  Observations add 1 to the raw id, so decoding a raw
# Footwork (162) naively as CARD_NAMES[162 - 1] shows Follow-Up.  Keep these maps raw; use the observation id only
# when reading obs/hand.
CARD = {n: i for i, n in enumerate(native.CARD_NAMES)}
RELIC = {n: i for i, n in enumerate(native.RELIC_NAMES)}
ENC = {n: i for i, n in enumerate(native.ENCOUNTER_NAMES)}
ROOM = {"MONSTER": 4, "ELITE": 3, "BOSS": 6}

# Basic cards are shared display names across four colors.  A Silent scenario must use the Silent
# raw variants, not whichever Strike/Defend happens to be first in CARD_NAMES (Strike_B/Defend_B).
STRIKE = native.CARD_IDS.index("Strike_G")
DEFEND = native.CARD_IDS.index("Defend_G")
SURVIVOR, NEUTRALIZE = CARD["Survivor"], CARD["Neutralize"]


def deck(*cards, strikes=3, defends=3, survivor=True, neutralize=True):
    d = [[STRIKE, 0]] * strikes + [[DEFEND, 0]] * defends
    if survivor:
        d.append([SURVIVOR, 0])
    if neutralize:
        d.append([NEUTRALIZE, 0])
    for c in cards:
        d.append([CARD[c], 0])
    return d


# card -> (deck, encounters[(name, room, human_hp_loss)])
CARDS = {
    "Footwork": (deck("Footwork", "Footwork", defends=5), [("Lagavulin", "ELITE", 14), ("Gremlin Nob", "ELITE", 12)]),
    "Catalyst": (deck("Catalyst", "Catalyst", "Deadly Poison", "Deadly Poison", "Bouncing Flask"),
                 [("Hexaghost", "BOSS", 24), ("Lagavulin", "ELITE", 13)]),
    "Well-Laid Plans": (deck("Well-Laid Plans", "Well-Laid Plans", "Backflip", "Backflip"),
                        [("Gremlin Nob", "ELITE", 12), ("Lagavulin", "ELITE", 14)]),
    "Tools of the Trade": (deck("Tools of the Trade", "Tools of the Trade"), [("Lagavulin", "ELITE", 13)]),
    "Backflip": (deck("Backflip", "Backflip"), [("Gremlin Nob", "ELITE", 11)]),
    "Acrobatics": (deck("Acrobatics", "Acrobatics"), [("Gremlin Nob", "ELITE", 11)]),
    "Prepared": (deck("Prepared", "Prepared"), [("Jaw Worm", "MONSTER", 7)]),
    "Noxious Fumes": (deck("Noxious Fumes", "Noxious Fumes", "Deadly Poison", "Deadly Poison"),
                      [("Lagavulin", "ELITE", 12)]),
    "After Image": (deck("After Image", "After Image"), [("Gremlin Nob", "ELITE", 11)]),
    "Wraith Form": (deck("Wraith Form"), [("Lagavulin", "ELITE", 12)]),
    "Burst": (deck("Burst", "Burst", "Backflip", "Backflip"), [("Lagavulin", "ELITE", 12)]),
    "Grand Finale": (deck("Grand Finale", "Grand Finale", strikes=2, defends=2), [("Cultist", "MONSTER", 6)]),
    "Blade Dance": (deck("Blade Dance", "Blade Dance"), [("Jaw Worm", "MONSTER", 7)]),
    "Cloak and Dagger": (deck("Cloak and Dagger", "Cloak and Dagger"), [("Jaw Worm", "MONSTER", 7)]),
    "Infinite Blades": (deck("Infinite Blades", "Infinite Blades"), [("Jaw Worm", "MONSTER", 7)]),
    "Accuracy": (deck("Accuracy", "Accuracy", "Blade Dance", "Blade Dance"), [("Cultist", "MONSTER", 6)]),
    "Storm of Steel": (deck("Storm of Steel", "Storm of Steel"), [("Cultist", "MONSTER", 6)]),
    "Corpse Explosion": (deck("Corpse Explosion", "Corpse Explosion", "Deadly Poison", "Deadly Poison"),
                         [("Lagavulin", "ELITE", 12)]),
    "Blur": (deck("Blur", "Blur", defends=5), [("Gremlin Nob", "ELITE", 11)]),
    "Dodge and Roll": (deck("Dodge and Roll", "Dodge and Roll", defends=5), [("Gremlin Nob", "ELITE", 11)]),
    "Malaise": (deck("Malaise", "Malaise"), [("Lagavulin", "ELITE", 12)]),
    "Piercing Wail": (deck("Piercing Wail", "Piercing Wail"), [("Lagavulin", "ELITE", 12)]),
    "Leg Sweep": (deck("Leg Sweep", "Leg Sweep", defends=4), [("Gremlin Nob", "ELITE", 12)]),
    "Calculated Gamble": (deck("Calculated Gamble", "Calculated Gamble"), [("Cultist", "MONSTER", 6)]),
    "Reflex": (deck("Reflex", "Reflex", "Acrobatics", "Acrobatics"), [("Cultist", "MONSTER", 6)]),
    "Tactician": (deck("Tactician", "Tactician", "Acrobatics", "Acrobatics"), [("Cultist", "MONSTER", 6)]),
    "Sneaky Strike": (deck("Sneaky Strike", "Sneaky Strike", "Acrobatics", "Acrobatics"), [("Cultist", "MONSTER", 6)]),
    "Eviscerate": (deck("Eviscerate", "Eviscerate", "Acrobatics", "Acrobatics"), [("Cultist", "MONSTER", 6)]),
    "Setup": (deck("Setup", "Setup", "Backflip"), [("Cultist", "MONSTER", 6)]),
    "Nightmare": (deck("Nightmare", "Nightmare"), [("Cultist", "MONSTER", 6)]),
    "Phantasmal Killer": (deck("Phantasmal Killer", "Phantasmal Killer"), [("Gremlin Nob", "ELITE", 11)]),
    "Envenom": (deck("Envenom", "Envenom", strikes=5), [("Lagavulin", "ELITE", 12)]),
    "Outmaneuver": (deck("Outmaneuver", "Outmaneuver"), [("Cultist", "MONSTER", 6)]),
    "Caltrops": (deck("Caltrops", "Caltrops"), [("Jaw Worm", "MONSTER", 7)]),
    "Expertise": (deck("Expertise", "Expertise"), [("Cultist", "MONSTER", 6)]),
}

RELICS = ["Runic Pyramid", "Snecko Eye", "Chemical X", "Tingsha", "Tough Bandages", "Wrist Blade", "Kunai",
          "Shuriken", "Ornamental Fan", "Letter Opener", "Ice Cream", "Mummified Hand", "Sundial", "Unceasing Top",
          "Dead Branch", "Sozu", "Velvet Choker"]


def seed_for(*parts):
    h = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return max(1, int.from_bytes(h, "little"))


POISON = {"Catalyst", "Noxious Fumes", "Corpse Explosion"}


def fair_encounter(card, enc, room, target):
    """A20 elites with a starter + two-card deck are not learnable; keep the fight fair and let the card's effect show."""
    if not fair or room == "MONSTER":
        return enc, room, target
    if card in POISON:
        return "Gremlin Gang", "MONSTER", 9
    return "Jaw Worm", "MONSTER", 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT.parent / "data" / "sts_human" / "synthetic_single_card_relic.jsonl"))
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--fair", action="store_true",
                    help="replace elite/boss encounters with fair monsters (starter decks cannot beat A20 elites)")
    a = ap.parse_args()
    global fair
    fair = a.fair
    rows = []
    gid = 0
    for card, (cards, encs) in CARDS.items():
        for enc0, room0, target0 in encs:
            enc, room, target = fair_encounter(card, enc0, room0, target0)
            gid += 1
            for i in range(a.seeds):
                rows.append({
                    "run": gid,
                    "seed": seed_for("card", card, enc, i), "ascension": 20, "modifier": 0, "floor": 1, "act": 1,
                    "hp": 70, "max_hp": 70, "gold": 0, "character": "SILENT", "room": ROOM[room],
                    "encounter": ENC[enc], "deck": cards, "relics": [[RELIC["Ring Of The Snake"], 0]],
                    "potions": [], "human_hp_loss": float(target), "human_potions": 0,
                    "source": "synthetic_single_card", "focus": card,
                })
    for relic in RELICS:
        for enc0, room0, target0 in (("Cultist", "MONSTER", 6), ("Lagavulin", "ELITE", 13)):
            enc, room, target = fair_encounter(relic, enc0, room0, target0)
            gid += 1
            for i in range(a.seeds):
                rows.append({
                    "run": gid,
                    "seed": seed_for("relic", relic, enc, i), "ascension": 20, "modifier": 0, "floor": 1, "act": 1,
                    "hp": 70, "max_hp": 70, "gold": 0, "character": "SILENT", "room": ROOM[room],
                    "encounter": ENC[enc], "deck": deck(), "relics": [[RELIC[relic], 0]],
                    "potions": [], "human_hp_loss": float(target), "human_potions": 0,
                    "source": "synthetic_single_relic", "focus": relic,
                })
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} scenarios to {out} ({len(CARDS)} cards, {len(RELICS)} relics)")


if __name__ == "__main__":
    main()
