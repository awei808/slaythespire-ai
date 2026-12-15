"""Hand-designed tight Silent card, relic, and synergy combat curriculum v3.1.

v3.1 keeps the v3 focus coverage but removes the generic all-upgraded backbone: every deck is lean,
only the focus is upgraded, and each scene was accepted only if the correct line wins with <=3 HP loss
while random play and the no-focus (or no-relic) control both lose HP or lose the fight.

Deck/relic ids are raw enum ids: CARD_NAMES[raw], RELIC_NAMES[raw]. Observation ids are raw+1.
Run the validator before training:

    python verify/curriculum_v31_check.py
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bindings"))
sys.path.insert(0, str(ROOT / "build" / "core" / "Release"))
from sts_rl import native  # noqa: E402

# Resolve cards by unique internal ID. Display names are aliases only when unique; the
# generic Silent starter names are pinned to their *_G variants for this curriculum.
CARD_RAW_ID = {}
_card_display_ids = {}
for i, (display, ident) in enumerate(zip(native.CARD_NAMES, native.CARD_IDS)):
    if i == 0:
        continue
    if ident in CARD_RAW_ID:
        raise ValueError(f"duplicate internal card ID {ident!r}")
    CARD_RAW_ID[ident] = i
    _card_display_ids.setdefault(display, []).append((ident, i))
for display, rows in _card_display_ids.items():
    if len(rows) == 1:
        CARD_RAW_ID[display] = rows[0][1]
    elif display in ("Strike", "Defend"):
        silent_id = f"{display}_G"
        CARD_RAW_ID[display] = next(raw for ident, raw in rows if ident == silent_id)
    else:
        raise ValueError(f"ambiguous card display name {display!r}: {[ident for ident, _ in rows]}")

RELIC_RAW_ID = {}
for i, display in enumerate(native.RELIC_NAMES):
    if display == "Invalid":
        continue
    if display in RELIC_RAW_ID:
        raise ValueError(f"ambiguous relic display name {display!r}")
    RELIC_RAW_ID[display] = i
ENC = {name: i for i, name in enumerate(native.ENCOUNTER_NAMES)}
ROOM = {"MONSTER": 4, "ELITE": 3, "BOSS": 6}

SOURCE_CARD = "synthetic_single_card_relic_v31"
SOURCE_SYNERGY = {"discard": "synthetic_synergy_discard_v31",
                  "shiv": "synthetic_synergy_shiv_v31",
                  "poison": "synthetic_synergy_poison_v31"}

# (tag, deck [(card, upgraded, copies)], encounter, hp, seed, measured correct-line hp loss, focus payoff)
SPEC = {
    "card": {
        "Accuracy": [
            ("ac2", [("Accuracy", 1, 1), ("Blade Dance", 0, 2), ("Dodge and Roll", 0, 1), ("Backflip", 0, 2), ("Quick Slash", 0, 1)], "Blue Slaver", 55, 1, 0, "Accuracy"),
        ],
        "Acrobatics": [
            ("a3", [("Acrobatics", 1, 1), ("Tactician", 1, 1), ("Eviscerate", 0, 1), ("Leg Sweep", 0, 1), ("Dodge and Roll", 0, 1)], "Jaw Worm", 55, 2, 0, "Acrobatics"),
            ("a1", [("Acrobatics", 1, 1), ("Tactician", 0, 1), ("Reflex", 0, 1), ("Sneaky Strike", 1, 1), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1)], "Cultist", 55, 1, 0, "Acrobatics"),
        ],
        "After Image": [
            ("i4", [("After Image", 1, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 1), ("Quick Slash", 0, 3)], "Cultist", 55, 1, 0, "After Image"),
            ("i4", [("After Image", 1, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 1), ("Quick Slash", 0, 3)], "Cultist", 55, 2, 0, "After Image"),
        ],
        "Backflip": [
            ("b2", [("Backflip", 1, 2), ("Dodge and Roll", 0, 2), ("Quick Slash", 0, 2)], "Jaw Worm", 55, 1, 0, "Backflip"),
            ("b1", [("Backflip", 1, 2), ("Dodge and Roll", 0, 1), ("Quick Slash", 0, 3)], "Jaw Worm", 55, 1, 0, "Backflip"),
        ],
        "Blade Dance": [
            ("bd1", [("Blade Dance", 1, 1), ("Accuracy", 1, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 1), ("Quick Slash", 0, 1), ("Nightmare", 0, 1)], "Blue Slaver", 55, 1, 3, "Blade Dance"),
            ("bd2", [("Blade Dance", 1, 1), ("Accuracy", 1, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 2), ("Slice", 0, 1)], "Jaw Worm", 55, 1, 0, "Blade Dance"),
        ],
        "Blur": [
            ("bl1", [("Blur", 1, 2), ("Dodge and Roll", 0, 1), ("Quick Slash", 0, 2), ("Backflip", 0, 1)], "Cultist", 55, 1, 0, "Blur"),
            ("bl1", [("Blur", 1, 2), ("Dodge and Roll", 0, 1), ("Quick Slash", 0, 2), ("Backflip", 0, 1)], "Cultist", 55, 4, 0, "Blur"),
        ],
        "Burst": [
            ("bu2", [("Burst", 1, 1), ("Backflip", 0, 2), ("Dodge and Roll", 0, 1), ("Quick Slash", 0, 2)], "Cultist", 55, 1, 0, "Burst"),
            ("bu1", [("Burst", 1, 1), ("Leg Sweep", 0, 1), ("Dodge and Roll", 0, 1), ("Quick Slash", 0, 2), ("Backflip", 0, 1)], "Cultist", 55, 1, 0, "Burst"),
        ],
        "Calculated Gamble": [
            ("cg3", [("Calculated Gamble", 1, 1), ("Tactician", 0, 1), ("Reflex", 0, 1), ("Sneaky Strike", 1, 1), ("Dodge and Roll", 0, 2), ("Slice", 0, 2)], "Jaw Worm", 55, 1, 0, "Calculated Gamble"),
            ("cg3", [("Calculated Gamble", 1, 1), ("Tactician", 0, 1), ("Reflex", 0, 1), ("Sneaky Strike", 1, 1), ("Dodge and Roll", 0, 2), ("Slice", 0, 2)], "Jaw Worm", 55, 3, 0, "Calculated Gamble"),
        ],
        "Caltrops": [
            ("ca5", [("Caltrops", 1, 1), ("Leg Sweep", 0, 2), ("Backflip", 0, 1)], "Three Byrds", 55, 1, 2, "Caltrops"),
        ],
        "Catalyst": [
            ("c2", [("Catalyst", 1, 1), ("Deadly Poison", 0, 2), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1), ("Quick Slash", 0, 1)], "Blue Slaver", 55, 1, 0, "Catalyst"),
            ("c2", [("Catalyst", 1, 1), ("Deadly Poison", 0, 2), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1), ("Quick Slash", 0, 1)], "Jaw Worm", 55, 1, 2, "Catalyst"),
        ],
        "Cloak and Dagger": [
            ("cd1", [("Cloak and Dagger", 1, 1), ("Accuracy", 1, 2), ("Dodge and Roll", 0, 2), ("Quick Slash", 0, 1)], "Blue Slaver", 55, 1, 0, "Cloak and Dagger"),
            ("cd1", [("Cloak and Dagger", 1, 1), ("Accuracy", 1, 2), ("Dodge and Roll", 0, 2), ("Quick Slash", 0, 1)], "Blue Slaver", 55, 2, 0, "Cloak and Dagger"),
        ],
        "Corpse Explosion": [
            ("ce7", [("Corpse Explosion", 1, 1), ("Deadly Poison", 0, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 1)], "Two Fungi Beasts", 55, 1, 0, "Corpse Explosion"),
            ("ce6", [("Corpse Explosion", 1, 1), ("Deadly Poison", 0, 1), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1)], "Two Fungi Beasts", 55, 1, 0, "Corpse Explosion"),
        ],
        "Dodge and Roll": [
            ("dr1", [("Dodge and Roll", 1, 2), ("Blur", 0, 1), ("Quick Slash", 0, 2), ("Backflip", 0, 1)], "Cultist", 55, 1, 0, "Dodge and Roll"),
            ("dr2", [("Dodge and Roll", 1, 2), ("Backflip", 0, 2), ("Quick Slash", 0, 2)], "Cultist", 55, 1, 0, "Dodge and Roll"),
        ],
        "Envenom": [
            ("en1", [("Envenom", 1, 1), ("Blade Dance", 0, 2), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1)], "Blue Slaver", 55, 1, 0, "Envenom"),
            ("en2", [("Envenom", 1, 1), ("Blade Dance", 0, 1), ("Infinite Blades", 1, 1), ("Dodge and Roll", 0, 2)], "Blue Slaver", 55, 1, 0, "Envenom"),
        ],
        "Eviscerate": [
            ("ev1", [("Eviscerate", 1, 1), ("Acrobatics", 0, 2), ("Tactician", 0, 1), ("Leg Sweep", 0, 1), ("Dodge and Roll", 0, 1)], "Jaw Worm", 55, 1, 0, "Eviscerate"),
            ("ev1", [("Eviscerate", 1, 1), ("Acrobatics", 0, 2), ("Tactician", 0, 1), ("Leg Sweep", 0, 1), ("Dodge and Roll", 0, 1)], "Blue Slaver", 55, 1, 0, "Eviscerate"),
        ],
        "Expertise": [
            ("ex3", [("Expertise", 1, 1), ("Quick Slash", 0, 3), ("Dodge and Roll", 0, 2), ("Backflip", 0, 1)], "Cultist", 55, 1, 1, "Expertise"),
            ("ex4", [("Expertise", 1, 1), ("Prepared", 0, 1), ("Tactician", 1, 1), ("Eviscerate", 0, 1), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1)], "Cultist", 55, 2, 0, "Expertise"),
        ],
        "Footwork": [
            ("f4", [("Footwork", 1, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 1), ("Quick Slash", 0, 2), ("Nightmare", 0, 1)], "Cultist", 55, 1, 0, "Footwork"),
            ("f3", [("Footwork", 1, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 1), ("Quick Slash", 0, 1), ("Predator", 0, 1)], "Cultist", 55, 1, 0, "Footwork"),
        ],
        "Grand Finale": [
            ("g3", [("Grand Finale", 1, 1), ("Acrobatics", 0, 2), ("Prepared", 0, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 1)], "Chosen", 55, 1, 0, "Grand Finale"),
            ("g3", [("Grand Finale", 1, 1), ("Acrobatics", 0, 2), ("Prepared", 0, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 1)], "Chosen", 55, 2, 0, "Grand Finale"),
        ],
        "Infinite Blades": [
            ("ib1", [("Infinite Blades", 1, 1), ("Accuracy", 1, 2), ("Dodge and Roll", 0, 2), ("Backflip", 0, 1)], "Jaw Worm", 55, 1, 1, "Infinite Blades"),
            ("ib2", [("Infinite Blades", 1, 1), ("Accuracy", 1, 1), ("Dodge and Roll", 0, 2), ("Quick Slash", 0, 2), ("Backflip", 0, 1)], "Jaw Worm", 55, 1, 3, "Infinite Blades"),
        ],
        "Leg Sweep": [
            ("ls1", [("Leg Sweep", 1, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 1), ("Quick Slash", 0, 2)], "Cultist", 55, 1, 0, "Leg Sweep"),
            ("ls2", [("Leg Sweep", 1, 2), ("Quick Slash", 0, 3)], "Jaw Worm", 55, 1, 0, "Leg Sweep"),
        ],
        "Malaise": [
            ("ma2", [("Malaise", 1, 1), ("Predator", 1, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 1)], "Cultist", 55, 1, 0, "Malaise"),
            ("ma1", [("Malaise", 1, 1), ("Deadly Poison", 0, 2), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1)], "Blue Slaver", 55, 1, 0, "Malaise"),
        ],
        "Nightmare": [
            ("ni2", [("Nightmare", 1, 1), ("Wraith Form", 0, 1), ("Predator", 1, 1), ("Dodge and Roll", 0, 2)], "Cultist", 55, 2, 0, "Nightmare"),
            ("ni2", [("Nightmare", 1, 1), ("Wraith Form", 0, 1), ("Predator", 1, 1), ("Dodge and Roll", 0, 2)], "Cultist", 55, 1, 0, "Nightmare"),
        ],
        "Noxious Fumes": [
            ("n2", [("Noxious Fumes", 1, 1), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1), ("Leg Sweep", 0, 1), ("Quick Slash", 0, 1)], "Cultist", 55, 1, 0, "Noxious Fumes"),
            ("n2", [("Noxious Fumes", 1, 1), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1), ("Leg Sweep", 0, 1), ("Quick Slash", 0, 1)], "Cultist", 55, 2, 0, "Noxious Fumes"),
        ],
        "Outmaneuver": [
            ("om2", [("Outmaneuver", 1, 1), ("Leg Sweep", 0, 1), ("Predator", 1, 2), ("Backflip", 0, 1)], "Blue Slaver", 55, 1, 0, "Outmaneuver"),
            ("om2", [("Outmaneuver", 1, 1), ("Leg Sweep", 0, 1), ("Predator", 1, 2), ("Backflip", 0, 1)], "Blue Slaver", 55, 3, 1, "Outmaneuver"),
        ],
        "Phantasmal Killer": [
            ("pk3", [("Phantasmal Killer", 1, 1), ("Predator", 0, 1), ("Leg Sweep", 0, 1), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1)], "Cultist", 55, 1, 0, "Phantasmal Killer"),
            ("pk3", [("Phantasmal Killer", 1, 1), ("Predator", 0, 1), ("Leg Sweep", 0, 1), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1)], "Cultist", 55, 2, 0, "Phantasmal Killer"),
        ],
        "Piercing Wail": [
            ("pw1", [("Piercing Wail", 1, 2), ("Dodge and Roll", 0, 2), ("Backflip", 0, 1), ("Quick Slash", 0, 2)], "Jaw Worm", 55, 1, 0, "Piercing Wail"),
            ("pw2", [("Piercing Wail", 1, 2), ("Dodge and Roll", 0, 2), ("Quick Slash", 0, 2), ("Slice", 0, 1)], "Blue Slaver", 55, 1, 0, "Piercing Wail"),
        ],
        "Prepared": [
            ("p2", [("Prepared", 1, 1), ("Tactician", 0, 1), ("Eviscerate", 0, 1), ("Dodge and Roll", 0, 2)], "Jaw Worm", 55, 1, 0, "Prepared"),
        ],
        "Reflex": [
            ("rf2", [("Reflex", 1, 1), ("Acrobatics", 0, 1), ("Prepared", 0, 1), ("Sneaky Strike", 1, 1), ("Dodge and Roll", 0, 2)], "Cultist", 55, 1, 0, "Reflex"),
            ("rf3", [("Reflex", 1, 1), ("Acrobatics", 0, 1), ("Tactician", 1, 1), ("Eviscerate", 0, 1), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1)], "Blue Slaver", 55, 2, 0, "Reflex"),
        ],
        "Setup": [
            ("se2", [("Setup", 1, 1), ("Predator", 1, 2), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1)], "Blue Slaver", 55, 1, 0, "Setup"),
            ("se2", [("Setup", 1, 1), ("Predator", 1, 2), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1)], "Blue Slaver", 55, 2, 0, "Setup"),
        ],
        "Sneaky Strike": [
            ("ss2", [("Sneaky Strike", 1, 1), ("Calculated Gamble", 0, 1), ("Reflex", 0, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 1)], "Cultist", 55, 1, 0, "Sneaky Strike"),
            ("ss2", [("Sneaky Strike", 1, 1), ("Calculated Gamble", 0, 1), ("Reflex", 0, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 1)], "Jaw Worm", 55, 1, 0, "Sneaky Strike"),
        ],
        "Storm of Steel": [
            ("so1", [("Storm of Steel", 1, 1), ("Accuracy", 1, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 2), ("Quick Slash", 0, 1)], "Jaw Worm", 55, 1, 0, "Storm of Steel"),
            ("so2", [("Storm of Steel", 1, 1), ("Accuracy", 1, 2), ("Dodge and Roll", 0, 2), ("Backflip", 0, 1)], "Jaw Worm", 55, 1, 0, "Storm of Steel"),
        ],
        "Tactician": [
            ("tc2", [("Tactician", 1, 1), ("Prepared", 0, 1), ("Sneaky Strike", 1, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 1)], "Cultist", 55, 1, 0, "Tactician"),
            ("tc1", [("Tactician", 1, 1), ("Acrobatics", 0, 2), ("Eviscerate", 0, 1), ("Leg Sweep", 0, 1)], "Blue Slaver", 55, 1, 0, "Tactician"),
        ],
        "Tools of the Trade": [
            ("t2", [("Tools of the Trade", 1, 1), ("Tactician", 0, 1), ("Eviscerate", 0, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 1)], "Blue Slaver", 55, 1, 0, "Tools of the Trade"),
            ("t1", [("Tools of the Trade", 1, 1), ("Tactician", 0, 1), ("Reflex", 0, 1), ("Sneaky Strike", 1, 1), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1)], "Blue Slaver", 55, 1, 0, "Tools of the Trade"),
        ],
        "Well-Laid Plans": [
            ("w6", [("Well-Laid Plans", 1, 1), ("Nightmare", 0, 1), ("Catalyst", 0, 1), ("Deadly Poison", 0, 1), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1)], "Jaw Worm", 55, 1, 0, "Well-Laid Plans"),
            ("w7", [("Well-Laid Plans", 1, 1), ("Predator", 1, 1), ("Eviscerate", 0, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 1)], "Cultist", 55, 1, 0, "Well-Laid Plans"),
        ],
        "Wraith Form": [
            ("wf2", [("Wraith Form", 1, 1), ("Predator", 1, 1), ("Quick Slash", 0, 3)], "Blue Slaver", 55, 1, 3, "Wraith Form"),
            ("wf2", [("Wraith Form", 1, 1), ("Predator", 1, 1), ("Quick Slash", 0, 3)], "Jaw Worm", 55, 1, 2, "Wraith Form"),
        ],
    },
    "relic": {
        "Chemical X": [
            ("cx10", [("Skewer", 1, 1), ("Leg Sweep", 0, 1), ("Dodge and Roll", 0, 1)], "Orb Walker", 55, 1, 0, "Chemical X"),
            ("cx9", [("Skewer", 1, 1), ("Leg Sweep", 0, 1), ("Backflip", 0, 1)], "Orb Walker", 55, 1, 1, "Chemical X"),
        ],
        "Dead Branch": [
            ("db2", [("Adrenaline", 1, 1), ("Backstab", 0, 2), ("Calculated Gamble", 0, 1), ("Dodge and Roll", 0, 2)], "Jaw Worm", 55, 1, 0, "Dead Branch"),
            ("db1", [("Adrenaline", 1, 1), ("Backstab", 0, 2), ("Piercing Wail", 0, 1), ("Calculated Gamble", 0, 1), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1)], "Blue Slaver", 55, 1, 0, "Dead Branch"),
        ],
        "Ice Cream": [
            ("ic2", [("Eviscerate", 1, 1), ("Predator", 1, 1), ("Leg Sweep", 0, 1), ("Backflip", 0, 1)], "Blue Slaver", 55, 1, 0, "Ice Cream"),
            ("ic2", [("Eviscerate", 1, 1), ("Predator", 1, 1), ("Leg Sweep", 0, 1), ("Backflip", 0, 1)], "Blue Slaver", 55, 2, 0, "Ice Cream"),
        ],
        "Mummified Hand": [
            ("mh3", [("Footwork", 0, 1), ("Accuracy", 0, 1), ("Infinite Blades", 0, 1), ("Quick Slash", 0, 2), ("Dodge and Roll", 0, 1)], "Jaw Worm", 55, 1, 0, "Mummified Hand"),
            ("mh4", [("Footwork", 0, 1), ("After Image", 0, 1), ("Infinite Blades", 0, 1), ("Quick Slash", 0, 2), ("Backflip", 0, 1)], "Jaw Worm", 55, 1, 0, "Mummified Hand"),
        ],
        "Snecko Eye": [
            ("sn5", [("Wraith Form", 0, 1), ("Eviscerate", 0, 1), ("Nightmare", 0, 1), ("Leg Sweep", 0, 1)], "Orb Walker", 55, 1, 2, "Snecko Eye"),
            ("sn5", [("Wraith Form", 0, 1), ("Eviscerate", 0, 1), ("Nightmare", 0, 1), ("Leg Sweep", 0, 1)], "Chosen", 55, 1, 0, "Snecko Eye"),
        ],
        "Tingsha": [
            ("ti1", [("Calculated Gamble", 1, 1), ("Acrobatics", 0, 2), ("Prepared", 0, 1), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1)], "Blue Slaver", 55, 1, 0, "Tingsha"),
            ("ti2", [("Calculated Gamble", 1, 1), ("Acrobatics", 0, 2), ("Tactician", 0, 1), ("Dodge and Roll", 0, 1)], "Jaw Worm", 55, 1, 0, "Tingsha"),
        ],
        "Tough Bandages": [
            ("tb4", [("Acrobatics", 0, 3), ("Prepared", 0, 1), ("Quick Slash", 0, 2)], "Jaw Worm", 55, 1, 0, "Tough Bandages"),
            ("tb4", [("Acrobatics", 0, 3), ("Prepared", 0, 1), ("Quick Slash", 0, 2)], "Cultist", 55, 1, 0, "Tough Bandages"),
        ],
    },
    "discard": {
        "d5": [
            ("d5", [("Acrobatics", 1, 1), ("Tactician", 1, 1), ("Eviscerate", 1, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 2), ("Quick Slash", 0, 1)], "Cultist", 55, 3, 0, "Tactician"),
            ("d5", [("Acrobatics", 1, 1), ("Tactician", 1, 1), ("Eviscerate", 1, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 2), ("Quick Slash", 0, 1)], "Cultist", 55, 4, 0, "Tactician"),
            ("d5", [("Acrobatics", 1, 1), ("Tactician", 1, 1), ("Eviscerate", 1, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 2), ("Quick Slash", 0, 1)], "Jaw Worm", 55, 1, 0, "Tactician"),
        ],
        "d8": [
            ("d8", [("Tools of the Trade", 1, 1), ("Tactician", 1, 1), ("Reflex", 1, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 2), ("Quick Slash", 0, 1)], "Cultist", 55, 3, 0, "Reflex"),
        ],
        "d6": [
            ("d6", [("Prepared", 1, 1), ("Reflex", 1, 1), ("Sneaky Strike", 1, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 2), ("Quick Slash", 0, 1)], "Cultist", 55, 3, 0, "Reflex"),
            ("d6", [("Prepared", 1, 1), ("Reflex", 1, 1), ("Sneaky Strike", 1, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 2), ("Quick Slash", 0, 1)], "Cultist", 55, 4, 0, "Reflex"),
        ],
        "d1": [
            ("d1", [("Acrobatics", 1, 1), ("Tactician", 1, 1), ("Eviscerate", 1, 1), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1)], "Jaw Worm", 55, 1, 0, "Tactician"),
        ],
        "d2": [
            ("d2", [("Prepared", 1, 1), ("Reflex", 1, 1), ("Sneaky Strike", 1, 1), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1)], "Jaw Worm", 55, 1, 0, "Reflex"),
        ],
    },
    "shiv": {
        "s4": [
            ("s4", [("Storm of Steel", 1, 1), ("Accuracy", 1, 1), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1)], "Cultist", 55, 3, 0, "Storm of Steel"),
            ("s4", [("Storm of Steel", 1, 1), ("Accuracy", 1, 1), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1)], "Blue Slaver", 55, 3, 0, "Storm of Steel"),
            ("s4", [("Storm of Steel", 1, 1), ("Accuracy", 1, 1), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1)], "Blue Slaver", 55, 4, 0, "Storm of Steel"),
        ],
        "s7": [
            ("s7", [("Cloak and Dagger", 1, 1), ("Accuracy", 1, 2), ("Dodge and Roll", 0, 2), ("Backflip", 0, 2), ("Quick Slash", 0, 1)], "Jaw Worm", 55, 1, 1, "Cloak and Dagger"),
        ],
        "s6": [
            ("s6", [("Infinite Blades", 1, 1), ("Accuracy", 1, 1), ("Blade Dance", 0, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 2), ("Quick Slash", 0, 1)], "Jaw Worm", 55, 1, 2, "Blade Dance"),
        ],
        "s5": [
            ("s5", [("Blade Dance", 1, 1), ("Accuracy", 1, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 2), ("Quick Slash", 0, 2)], "Blue Slaver", 55, 3, 3, "Blade Dance"),
        ],
        "s8": [
            ("s8", [("Storm of Steel", 1, 1), ("Accuracy", 1, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 2), ("Quick Slash", 0, 1)], "Jaw Worm", 55, 2, 0, "Storm of Steel"),
        ],
        "s1": [
            ("s1", [("Blade Dance", 1, 1), ("Accuracy", 1, 1), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1)], "Jaw Worm", 55, 2, 3, "Blade Dance"),
        ],
    },
    "poison": {
        "p8": [
            ("p8", [("Bouncing Flask", 1, 1), ("Catalyst", 1, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 2), ("Quick Slash", 0, 1)], "Jaw Worm", 55, 3, 2, "Catalyst"),
            ("p8", [("Bouncing Flask", 1, 1), ("Catalyst", 1, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 2), ("Quick Slash", 0, 1)], "Jaw Worm", 55, 3, 2, "Catalyst"),
        ],
        "p5": [
            ("p5", [("Catalyst", 1, 1), ("Deadly Poison", 0, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 2), ("Quick Slash", 0, 1)], "Jaw Worm", 55, 2, 2, "Catalyst"),
        ],
        "p3": [
            ("p3", [("Corpse Explosion", 1, 1), ("Deadly Poison", 0, 1), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1)], "Two Louse", 55, 4, 0, "Corpse Explosion"),
        ],
        "p4": [
            ("p4", [("Bouncing Flask", 1, 1), ("Catalyst", 1, 1), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1)], "Jaw Worm", 55, 2, 0, "Catalyst"),
        ],
        "p2": [
            ("p2", [("Noxious Fumes", 1, 1), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1), ("Quick Slash", 0, 1)], "Cultist", 55, 4, 0, "Noxious Fumes"),
        ],
        "p1": [
            ("p1", [("Catalyst", 1, 1), ("Deadly Poison", 0, 1), ("Dodge and Roll", 0, 1), ("Backflip", 0, 1)], "Jaw Worm", 55, 2, 0, "Catalyst"),
        ],
        "p7": [
            ("p7", [("Corpse Explosion", 1, 1), ("Deadly Poison", 0, 1), ("Dodge and Roll", 0, 2), ("Backflip", 0, 2), ("Quick Slash", 0, 1)], "Two Fungi Beasts", 55, 2, 0, "Corpse Explosion"),
        ],
    },
}


def expand(deck):
    names = []
    for name, upgraded, copies in deck:
        names.extend([(name, int(upgraded))] * int(copies))
    return names


def make_row(kind, key, scene):
    tag, deck, encounter, hp, seed, hp_loss, focus = scene
    names = expand(deck)
    missing = [n for n, _ in names if n not in CARD_RAW_ID]
    if missing:
        raise KeyError(f"{kind}/{key}: unknown cards {missing}")
    if encounter not in ENC:
        raise KeyError(f"{kind}/{key}: unknown encounter {encounter}")
    if kind == "card":
        source, relic_names = SOURCE_CARD, ("Ring Of The Snake",)
        if focus not in CARD_RAW_ID:
            raise KeyError(f"card focus {focus} is not a card")
        if all(n != focus for n, _ in names):
            raise KeyError(f"{key}: focus {focus} is not in the deck")
    elif kind == "relic":
        source, relic_names = SOURCE_CARD, (focus,)
        if focus not in RELIC_RAW_ID:
            raise KeyError(f"relic focus {focus} is not a relic")
    else:
        source, relic_names = SOURCE_SYNERGY[kind], ("Ring Of The Snake",)
    return {
        "seed": int(seed), "ascension": 20, "floor": 1, "act": 1,
        "hp": int(hp), "max_hp": int(hp), "gold": 0, "character": "SILENT",
        "room": ROOM["MONSTER"], "encounter": ENC[encounter],
        "deck": [[CARD_RAW_ID[n], up] for n, up in names],
        "relics": [[RELIC_RAW_ID[n], 0] for n in relic_names],
        "potions": [], "human_hp_loss": float(hp_loss), "human_potions": 0,
        "source": source, "focus": focus, "tag": tag,
    }


def build_all():
    files = {name: [] for name in (
        "synthetic_single_card_relic_v31.jsonl", "synthetic_synergy_discard_v31.jsonl",
        "synthetic_synergy_shiv_v31.jsonl", "synthetic_synergy_poison_v31.jsonl")}
    for key, scenes in SPEC["card"].items():
        files["synthetic_single_card_relic_v31.jsonl"].extend(make_row("card", key, s) for s in scenes)
    for key, scenes in SPEC["relic"].items():
        files["synthetic_single_card_relic_v31.jsonl"].extend(make_row("relic", key, s) for s in scenes)
    for theme in ("discard", "shiv", "poison"):
        for key, scenes in SPEC[theme].items():
            files[f"synthetic_synergy_{theme}_v31.jsonl"].extend(make_row(theme, key, s) for s in scenes)
    return files


def main():
    outdir = ROOT.parent / "data" / "sts_human"
    files = build_all()
    for name, rows in files.items():
        path = outdir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"wrote {len(rows)} scenarios: {path}")


if __name__ == "__main__":
    main()
