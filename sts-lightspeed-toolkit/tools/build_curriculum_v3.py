"""Hand-designed Silent card, relic, and synergy combat curriculum v3.

IDs in scenario rows use the simulator's raw enum IDs; names are resolved against native tables.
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

# Every row has its own complete non-starter deck: focus -> (support package, encounter).
# Packages emphasize the focus mechanic and include sufficient defense and damage to keep fights fair.
CARD_BUILDS = {
    "Footwork": [("Leg Sweep", "Backflip", "Dash", "Piercing Wail", "Dagger Spray", "Neutralize", "Footwork"), "Cultist"],
    "Catalyst": [("Bouncing Flask", "Deadly Poison", "Deadly Poison", "Poisoned Stab", "Backflip", "Leg Sweep", "Catalyst"), "Cultist"],
    "Well-Laid Plans": [("Wraith Form", "Leg Sweep", "Backflip", "Dash", "Piercing Wail", "Well-Laid Plans"), "Jaw Worm"],
    "Tools of the Trade": [("Acrobatics", "Tactician", "Reflex", "Sneaky Strike", "Leg Sweep", "Tools of the Trade"), "Cultist"],
    "Backflip": [("Footwork", "Dash", "Dagger Spray", "Leg Sweep", "Piercing Wail", "Backflip"), "Jaw Worm"],
    "Acrobatics": [("Tactician", "Reflex", "Sneaky Strike", "Calculated Gamble", "Leg Sweep", "Acrobatics"), "Cultist"],
    "Prepared": [("Tactician", "Reflex", "Sneaky Strike", "Dagger Spray", "Leg Sweep", "Prepared"), "Cultist"],
    "Noxious Fumes": [("Deadly Poison", "Bouncing Flask", "Catalyst", "Leg Sweep", "Backflip", "Noxious Fumes"), "Cultist"],
    "After Image": [("Blade Dance", "Cloak and Dagger", "Dagger Spray", "Footwork", "Backflip", "After Image"), "Jaw Worm"],
    "Wraith Form": [("Footwork", "Leg Sweep", "Dash", "Piercing Wail", "Backflip", "Wraith Form"), "Jaw Worm"],
    "Burst": [("Acrobatics", "Backflip", "Leg Sweep", "Dash", "Neutralize", "Burst"), "Cultist"],
    "Grand Finale": [("Acrobatics", "Prepared", "Calculated Gamble", "Backflip", "Leg Sweep", "Grand Finale"), "Cultist"],
    "Blade Dance": [("Accuracy", "Accuracy", "Cloak and Dagger", "Footwork", "Leg Sweep", "Blade Dance"), "Jaw Worm"],
    "Cloak and Dagger": [("Accuracy", "Blade Dance", "Footwork", "Backflip", "Leg Sweep", "Cloak and Dagger"), "Cultist"],
    "Infinite Blades": [("Accuracy", "Accuracy", "Footwork", "Leg Sweep", "Dash", "Infinite Blades"), "Cultist"],
    "Accuracy": [("Blade Dance", "Blade Dance", "Cloak and Dagger", "Footwork", "Leg Sweep", "Accuracy"), "Jaw Worm"],
    "Storm of Steel": [("Acrobatics", "Tactician", "Reflex", "Accuracy", "Leg Sweep", "Storm of Steel"), "Cultist"],
    "Corpse Explosion": [("Bouncing Flask", "Deadly Poison", "Catalyst", "Leg Sweep", "Backflip", "Corpse Explosion"), "Cultist"],
    "Blur": [("Footwork", "Backflip", "Dodge and Roll", "Dash", "Dagger Spray", "Blur"), "Jaw Worm"],
    "Dodge and Roll": [("Footwork", "Backflip", "Blur", "Dash", "Dagger Spray", "Dodge and Roll"), "Jaw Worm"],
    "Malaise": [("Wraith Form", "Leg Sweep", "Backflip", "Dash", "Neutralize", "Malaise"), "Jaw Worm"],
    "Piercing Wail": [("Footwork", "Leg Sweep", "Backflip", "Dash", "Dagger Spray", "Piercing Wail"), "Cultist"],
    "Leg Sweep": [("Footwork", "Backflip", "Dodge and Roll", "Dash", "Dagger Spray", "Leg Sweep"), "Jaw Worm"],
    "Calculated Gamble": [("Acrobatics", "Tactician", "Reflex", "Sneaky Strike", "Leg Sweep", "Calculated Gamble"), "Cultist"],
    "Reflex": [("Acrobatics", "Acrobatics", "Tactician", "Sneaky Strike", "Leg Sweep", "Reflex"), "Cultist"],
    "Tactician": [("Acrobatics", "Acrobatics", "Reflex", "Sneaky Strike", "Leg Sweep", "Tactician"), "Cultist"],
    "Sneaky Strike": [("Acrobatics", "Prepared", "Tactician", "Reflex", "Leg Sweep", "Sneaky Strike"), "Cultist"],
    "Eviscerate": [("Acrobatics", "Prepared", "Tactician", "Reflex", "Leg Sweep", "Eviscerate"), "Cultist"],
    "Setup": [("Nightmare", "Wraith Form", "Backflip", "Leg Sweep", "Dash", "Setup"), "Jaw Worm"],
    "Nightmare": [("Wraith Form", "Footwork", "Leg Sweep", "Backflip", "Dash", "Nightmare"), "Jaw Worm"],
    "Phantasmal Killer": [("Blade Dance", "Accuracy", "Dash", "Leg Sweep", "Backflip", "Phantasmal Killer"), "Cultist"],
    "Envenom": [("Blade Dance", "Cloak and Dagger", "Accuracy", "Leg Sweep", "Backflip", "Envenom"), "Cultist"],
    "Outmaneuver": [("Skewer", "Dash", "Leg Sweep", "Backflip", "Dagger Spray", "Outmaneuver"), "Cultist"],
    "Caltrops": [("Footwork", "Leg Sweep", "Dash", "Piercing Wail", "Dagger Spray", "Caltrops"), "Jaw Worm"],
    "Expertise": [("Acrobatics", "Tactician", "Reflex", "Sneaky Strike", "Leg Sweep", "Expertise"), "Cultist"],
}

ALT_SUPPORT = {
    "Footwork": ("Blur", "Dodge and Roll"), "Catalyst": ("Noxious Fumes", "Corpse Explosion"),
    "Well-Laid Plans": ("Blur", "Wraith Form"), "Tools of the Trade": ("Calculated Gamble", "Eviscerate"),
    "Backflip": ("Blur", "Dodge and Roll"), "Acrobatics": ("Prepared", "Calculated Gamble"),
    "Prepared": ("Acrobatics", "Calculated Gamble"), "Noxious Fumes": ("Corpse Explosion", "Crippling Cloud"),
    "After Image": ("Infinite Blades", "Accuracy"), "Wraith Form": ("Blur", "Dodge and Roll"),
    "Burst": ("Backflip", "Acrobatics"), "Grand Finale": ("Expertise", "Prepared"),
    "Blade Dance": ("Infinite Blades", "After Image"), "Cloak and Dagger": ("Blade Dance", "Accuracy"),
    "Infinite Blades": ("Blade Dance", "After Image"), "Accuracy": ("Infinite Blades", "After Image"),
    "Storm of Steel": ("Calculated Gamble", "Tactician"), "Corpse Explosion": ("Noxious Fumes", "Crippling Cloud"),
    "Blur": ("Dodge and Roll", "Backflip"), "Dodge and Roll": ("Blur", "Backflip"),
    "Malaise": ("Piercing Wail", "Wraith Form"), "Piercing Wail": ("Malaise", "Leg Sweep"),
    "Leg Sweep": ("Blur", "Dodge and Roll"), "Calculated Gamble": ("Acrobatics", "Reflex"),
    "Reflex": ("Prepared", "Calculated Gamble"), "Tactician": ("Prepared", "Calculated Gamble"),
    "Sneaky Strike": ("Dagger Throw", "Calculated Gamble"), "Eviscerate": ("Dagger Throw", "Calculated Gamble"),
    "Setup": ("Burst", "Backflip"), "Nightmare": ("Burst", "Wraith Form"),
    "Phantasmal Killer": ("Blade Dance", "Predator"), "Envenom": ("Blade Dance", "Infinite Blades"),
    "Outmaneuver": ("Skewer", "Predator"), "Caltrops": ("Footwork", "Piercing Wail"),
    "Expertise": ("Acrobatics", "Reflex"),
}

# Relic packages make the trigger visible: discard engine, shivs, multi-hit attacks, powers or energy sinks.
RELIC_BUILDS = {
    "Runic Pyramid": (("Acrobatics", "Tactician", "Reflex", "Sneaky Strike", "Leg Sweep", "Dash"), "Cultist"),
    "Snecko Eye": (("Wraith Form", "Corpse Explosion", "Malaise", "Dash", "Leg Sweep", "Backflip"), "Jaw Worm"),
    "Chemical X": (("Skewer", "Malaise", "Dash", "Leg Sweep", "Backflip", "Dagger Spray"), "Cultist"),
    "Tingsha": (("Acrobatics", "Prepared", "Calculated Gamble", "Tactician", "Reflex", "Sneaky Strike"), "Cultist"),
    "Tough Bandages": (("Acrobatics", "Prepared", "Calculated Gamble", "Tactician", "Reflex", "Leg Sweep"), "Cultist"),
    "Wrist Blade": (("Blade Dance", "Cloak and Dagger", "Accuracy", "Slice", "Leg Sweep", "Dash"), "Cultist"),
    "Kunai": (("Blade Dance", "Cloak and Dagger", "Accuracy", "Infinite Blades", "Leg Sweep", "Dash"), "Jaw Worm"),
    "Shuriken": (("Blade Dance", "Cloak and Dagger", "Accuracy", "Dagger Spray", "Leg Sweep", "Dash"), "Cultist"),
    "Ornamental Fan": (("Blade Dance", "Cloak and Dagger", "Accuracy", "Infinite Blades", "Leg Sweep", "Dash"), "Jaw Worm"),
    "Letter Opener": (("Blade Dance", "Cloak and Dagger", "Dagger Spray", "Accuracy", "Leg Sweep", "Dash"), "Cultist"),
    "Ice Cream": (("Skewer", "Malaise", "Dash", "Leg Sweep", "Backflip", "Dagger Spray"), "Jaw Worm"),
    "Mummified Hand": (("After Image", "Footwork", "Noxious Fumes", "Blade Dance", "Leg Sweep", "Dash"), "Cultist"),
    "Sundial": (("Acrobatics", "Prepared", "Calculated Gamble", "Tactician", "Reflex", "Sneaky Strike"), "Cultist"),
    "Unceasing Top": (("Blade Dance", "Cloak and Dagger", "Slice", "Dagger Spray", "Leg Sweep", "Dash"), "Jaw Worm"),
    "Dead Branch": (("Blade Dance", "Cloak and Dagger", "Storm of Steel", "Accuracy", "Leg Sweep", "Dash"), "Cultist"),
    "Sozu": (("Wraith Form", "Corpse Explosion", "Malaise", "Dash", "Leg Sweep", "Backflip"), "Jaw Worm"),
    "Velvet Choker": (("Skewer", "Dash", "Leg Sweep", "Backflip", "Dagger Spray", "Predator"), "Cultist"),
}

RELIC_ALT_SUPPORT = {
    "Runic Pyramid": ("Well-Laid Plans", "Backflip"), "Snecko Eye": ("Predator", "Skewer"),
    "Chemical X": ("Skewer", "Malaise"), "Tingsha": ("Dagger Throw", "Calculated Gamble"),
    "Tough Bandages": ("Acrobatics", "Prepared"), "Wrist Blade": ("Infinite Blades", "Accuracy"),
    "Kunai": ("Blade Dance", "After Image"), "Shuriken": ("Cloak and Dagger", "Accuracy"),
    "Ornamental Fan": ("Infinite Blades", "Blade Dance"), "Letter Opener": ("Backflip", "Acrobatics"),
    "Ice Cream": ("Whirlwind", "Skewer"), "Mummified Hand": ("After Image", "Noxious Fumes"),
    "Sundial": ("Prepared", "Acrobatics"), "Unceasing Top": ("Slice", "Dagger Spray"),
    "Dead Branch": ("Adrenaline", "Storm of Steel"), "Sozu": ("Backflip", "Wraith Form"),
    "Velvet Choker": ("Predator", "Skewer"),
}

# Four intentionally distinct decks for each core synergy. Encounters repeat only within each focus curriculum.
SYNERGY = {
    "discard": [
        (("Acrobatics", "Tactician", "Reflex", "Sneaky Strike", "Calculated Gamble", "Leg Sweep"), "Cultist"),
        (("Tools of the Trade", "Tactician", "Reflex", "Eviscerate", "Prepared", "Dash"), "Jaw Worm"),
        (("Acrobatics", "Tactician", "Sneaky Strike", "Eviscerate", "Backflip", "Dagger Spray"), "Cultist"),
        (("Calculated Gamble", "Reflex", "Tactician", "Prepared", "Footwork", "Leg Sweep"), "Jaw Worm"),
    ],
    "shiv": [
        (("Blade Dance", "Accuracy", "Cloak and Dagger", "After Image", "Leg Sweep", "Dash"), "Cultist"),
        (("Infinite Blades", "Accuracy", "Blade Dance", "Footwork", "Backflip"), "Jaw Worm"),
        (("Blade Dance", "Accuracy", "Cloak and Dagger", "Dagger Spray", "Leg Sweep"), "Cultist"),
        (("Cloak and Dagger", "Accuracy", "After Image", "Dash"), "Jaw Worm"),
    ],
    "poison": [
        (("Bouncing Flask", "Deadly Poison", "Catalyst", "Noxious Fumes", "Leg Sweep", "Backflip"), "Cultist"),
        (("Corpse Explosion", "Deadly Poison", "Catalyst", "Crippling Cloud", "Dash", "Leg Sweep"), "Jaw Worm"),
        (("Noxious Fumes", "Deadly Poison", "Bouncing Flask", "Corpse Explosion", "Footwork", "Backflip"), "Cultist"),
        (("Catalyst", "Bouncing Flask", "Deadly Poison", "Envenom", "Leg Sweep", "Dash"), "Jaw Worm"),
    ],
}

BASE_DEFENSE = ("Leg Sweep", "Backflip", "Dash", "Piercing Wail")

def seed_for(*parts):
    return max(1, int.from_bytes(hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest(), "little"))

def row(deck_names, encounter, focus, source, relic_names=("Ring Of The Snake",), copy_focus=4, seed_key=""):
    names = list(deck_names)
    if focus == "Grand Finale" and source == "synthetic_single_card_relic_v3":
        # Finale is deterministic only when the draw pile starts empty: seven-card custom decks fit the opening hand.
        names = (["Grand Finale"] * 4 + ["Acrobatics", "Prepared", "Dagger Spray"] if seed_key.endswith("0")
                 else ["Grand Finale"] * 4 + ["Calculated Gamble", "Backflip", "Dagger Throw"])
    elif source == "synthetic_single_card_relic_v3" and focus in RELIC_RAW_ID:
        variant = seed_key.endswith("1")
        relic_packages = {
            "Letter Opener": (("Acrobatics", "Backflip", "Leg Sweep", "Cloak and Dagger", "Blade Dance", "Calculated Gamble", "Footwork", "Dash", "Dagger Spray"),
                              ("Acrobatics", "Backflip", "Leg Sweep", "Dodge and Roll", "Cloak and Dagger", "Blade Dance", "Footwork", "Dash", "Dagger Spray")),
            "Ice Cream": (("Dash", "Predator", "Leg Sweep", "Wraith Form", "Corpse Explosion", "Dash", "Predator"),
                          ("Predator", "Dash", "Leg Sweep", "Wraith Form", "Corpse Explosion", "Predator", "Dash")),
            "Unceasing Top": (("Slice", "Prepared", "Neutralize", "Escape Plan", "Slice", "Prepared", "Neutralize", "Acrobatics", "Predator", "Dagger Spray"),
                              ("Slice", "Prepared", "Neutralize", "Escape Plan", "Slice", "Acrobatics", "Dagger Throw", "Dash", "Predator", "Dagger Spray")),
            "Dead Branch": (("Adrenaline", "Adrenaline", "Blade Dance", "Storm of Steel", "Accuracy", "Acrobatics", "Leg Sweep"),
                            ("Adrenaline", "Adrenaline", "Blade Dance", "Storm of Steel", "Footwork", "Acrobatics", "Leg Sweep")),
            "Velvet Choker": (("Blade Dance", "Blade Dance", "Infinite Blades", "Accuracy", "After Image", "Cloak and Dagger", "Footwork", "Dagger Spray", "Dash", "Prepared"),
                              ("Blade Dance", "Blade Dance", "Infinite Blades", "Accuracy", "After Image", "Cloak and Dagger", "Leg Sweep", "Dagger Spray", "Dash", "Prepared")),
            # Sundial counts shuffles; a seven-card deck cycles three times before the fight ends and makes the
            # every-third-shuffle energy visible, while Leg Sweep/Backflip keep the line at zero HP loss.
            "Sundial": (("Acrobatics", "Prepared", "Calculated Gamble", "Tactician", "Reflex", "Leg Sweep", "Dash"),
                        ("Acrobatics", "Prepared", "Calculated Gamble", "Tactician", "Reflex", "Backflip", "Dash")),
        }
        if focus in relic_packages:
            names = list(relic_packages[focus][int(variant)])
        else:
            names.extend(["Leg Sweep", "Dash", "Dagger Spray", "Predator", "Skewer", "Piercing Wail"])
    elif focus in CARD_RAW_ID:
        copies = 1 if focus == "Nightmare" else 7 if source == "synthetic_synergy_discard_v3" and focus == "Tactician" else copy_focus
        names.extend([focus] * copies)
        # Purpose-built shared backbone: attack throughput plus repeatable block, without starter cards.
        names.extend(["Leg Sweep", "Dash", "Dagger Spray", "Predator", "Skewer", "Piercing Wail"])
    else:
        # Relic-focused rows contain only the relic-specific package plus combat backbone.
        names.extend(["Leg Sweep", "Dash", "Dagger Spray", "Predator", "Skewer", "Piercing Wail"])
    return {
        "seed": seed_for(source, focus, encounter, seed_key), "ascension": 20, "floor": 1, "act": 1,
        "hp": 70, "max_hp": 70, "gold": 0, "character": "SILENT", "room": ROOM["MONSTER"],
        "encounter": ENC[encounter], "deck": [[CARD_RAW_ID[n], 1] for n in names],
        "relics": [[RELIC_RAW_ID[n], 0] for n in relic_names], "potions": [], "human_hp_loss": 0.0,
        "human_potions": 0, "source": source, "focus": focus,
    }

def build_all():
    single, discard, shiv, poison = [], [], [], []
    for focus, (package, enc) in CARD_BUILDS.items():
        for variant, encounter in enumerate((enc, "Jaw Worm" if enc == "Cultist" else "Cultist")):
            variant_package = list(package) if variant == 0 else list(package) + list(ALT_SUPPORT[focus])
            single.append(row(variant_package, encounter, focus, "synthetic_single_card_relic_v3", seed_key=f"card-{variant}"))
    for focus, (package, enc) in RELIC_BUILDS.items():
        for variant, encounter in enumerate((enc, "Jaw Worm" if enc == "Cultist" else "Cultist")):
            variant_package = list(package) if variant == 0 else list(package) + list(RELIC_ALT_SUPPORT[focus])
            single.append(row(variant_package, encounter, focus, "synthetic_single_card_relic_v3",
                              relic_names=(focus,), seed_key=f"relic-{variant}"))
    for theme, builds in SYNERGY.items():
        out = {"discard": discard, "shiv": shiv, "poison": poison}[theme]
        for idx, (package, enc) in enumerate(builds):
            focus = f"{theme}:{idx + 1}"
            for variant, encounter in enumerate((enc, "Jaw Worm" if enc == "Cultist" else "Cultist")):
                # Include a representative payoff in focus so the verifier can assert a play event.
                payoff = {"discard": "Tactician", "shiv": "Blade Dance", "poison": "Catalyst"}[theme]
                synergy_relics = ("Ring Of The Snake",)
                if theme == "shiv":
                    synergy_relics = ("Kunai", "Shuriken", "Ornamental Fan", "Ring Of The Snake")[idx:idx + 1]
                out.append(row(package, encounter, payoff, f"synthetic_synergy_{theme}_v3",
                               relic_names=synergy_relics, seed_key=focus + str(variant)))
    return single, discard, shiv, poison

def main():
    outdir = ROOT.parent / "data" / "sts_human"
    files = ("synthetic_single_card_relic_v3.jsonl", "synthetic_synergy_discard_v3.jsonl",
             "synthetic_synergy_shiv_v3.jsonl", "synthetic_synergy_poison_v3.jsonl")
    for name, rows in zip(files, build_all()):
        path = outdir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"wrote {len(rows)} scenarios: {path}")

if __name__ == "__main__":
    main()
