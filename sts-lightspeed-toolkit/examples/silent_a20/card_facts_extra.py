"""Extra card-fact columns appended to the simulator's 60 native CARD_FACTS.

The native table folds many Silent special effects into `magic` / `special` (Catalyst has no multiplier and its
upgraded row is identical to the base one; Well-Laid Plans only has magic 1/2; Tools of the Trade has no per-turn
draw/discard; Blade Dance has a shiv count but no shiv flag).  This module builds a second table of explicit
semantic columns, so the model can read the effect instead of having to learn it from the card id alone.

    python examples/silent_a20/card_facts_extra.py          # writes card_facts_extra_v1.npy + .json

The table is (2, cards, columns): base and upgraded rows, zero for cards without the effect.  `card_facts()` in
agent.py normalises every column by its max abs, the same way it normalises the native table.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "bindings"))
from sts_rl import native  # noqa: E402

VERSION = "v2"
COLUMNS = [
    "poison_mult",         # Catalyst: multiply poison on the enemy (2 / 3)
    "retain_n",            # Well-Laid Plans: cards retained at end of turn (1 / 2)
    "draw_turn",           # Tools of the Trade: draw per turn (1 / 1)
    "discard_turn",        # Tools of the Trade: discard per turn (1 / 1)
    "gen_shiv",            # on play: shivs added to hand (Blade Dance 3/4, Cloak and Dagger 1/1)
    "gen_shiv_turn",       # Infinite Blades: shivs per turn (1 / 1)
    "next_skill_twice",    # Burst: next skill played twice (1 / 1)
    "empty_draw_only",     # Grand Finale: playable only with an empty draw pile (1 / 1)
    "block_per_card",      # After Image: block per card played (1 / 1)
    "poison_turn",         # Noxious Fumes: poison per turn (2 / 3)
    "intangible_turns",    # Wraith Form: intangible turns (2 / 3)
    "on_discard",          # Reflex / Tactician / Sneaky Strike / Eviscerate care about being discarded
    "shiv_bonus",          # Accuracy: extra shiv damage (3 / 4)
    "shiv_from_discard",   # Storm of Steel: one shiv per discarded card
    "poison_explode",      # Corpse Explosion: poison damage to all when the target dies
    "retain_block",        # Blur: block is not removed at the start of the next turn
    "poison_on_attack",    # Envenom: poison per unblocked attack hit (1 / 1)
    "double_damage_next",  # Phantasmal Killer: double attack damage next turn (1 / 1)
    "next_card_free",      # Setup: next card costs 0 (1 / 1)
    "copy_next",           # Nightmare: copies of a chosen card next turn (3 / 4)
    "energy_next",         # Outmaneuver: energy next turn (2 / 3)
    "block_next",          # Dodge and Roll: block next turn (4 / 6)
    "thorns",              # Caltrops: thorns (3 / 5)
    "discard_all",         # Calculated Gamble: discard the hand (1 / 1)
    "draw_to_hand",        # Expertise: draw until N cards in hand (6 / 7)
    "str_down",            # Piercing Wail: temporary strength down (6 / 8)
    "str_down_x",          # Malaise: X energy -> strength down / weak (1 / 1 flag)
]

# name -> {column: (base, upgraded)}
SPEC = {
    "Catalyst": {"poison_mult": (2, 3)},
    "Well-Laid Plans": {"retain_n": (1, 2)},
    "Tools of the Trade": {"draw_turn": (1, 1), "discard_turn": (1, 1)},
    "Blade Dance": {"gen_shiv": (3, 4)},
    "Cloak and Dagger": {"gen_shiv": (1, 1)},
    "Infinite Blades": {"gen_shiv_turn": (1, 1)},
    "Burst": {"next_skill_twice": (1, 1)},
    "Grand Finale": {"empty_draw_only": (1, 1)},
    "After Image": {"block_per_card": (1, 1)},
    "Noxious Fumes": {"poison_turn": (2, 3)},
    "Wraith Form": {"intangible_turns": (2, 3)},
    "Reflex": {"on_discard": (1, 1)},
    "Tactician": {"on_discard": (1, 1)},
    "Sneaky Strike": {"on_discard": (1, 1)},
    "Eviscerate": {"on_discard": (1, 1)},
    "Accuracy": {"shiv_bonus": (3, 4)},
    "Storm of Steel": {"shiv_from_discard": (1, 1)},
    "Corpse Explosion": {"poison_explode": (1, 1)},
    "Blur": {"retain_block": (1, 1)},
    "Envenom": {"poison_on_attack": (1, 1)},
    "Phantasmal Killer": {"double_damage_next": (1, 1)},
    "Setup": {"next_card_free": (1, 1)},
    "Nightmare": {"copy_next": (3, 4)},
    "Outmaneuver": {"energy_next": (2, 3)},
    "Dodge and Roll": {"block_next": (4, 6)},
    "Caltrops": {"thorns": (3, 5)},
    "Calculated Gamble": {"discard_all": (1, 1)},
    "Expertise": {"draw_to_hand": (6, 7)},
    "Piercing Wail": {"str_down": (6, 8)},
    "Malaise": {"str_down_x": (1, 1)},
}


def build():
    n = len(native.CARD_NAMES)
    table = np.zeros((2, n, len(COLUMNS)), np.float32)
    ids = {}
    for i, name in enumerate(native.CARD_NAMES):
        ids.setdefault(name, []).append(i)
    missing = [name for name in SPEC if name not in ids]
    ambiguous = {name: ids[name] for name in SPEC if len(ids.get(name, ())) != 1}
    if missing:
        raise KeyError(f"cards not in native.CARD_NAMES: {missing}")
    if ambiguous:
        raise ValueError(f"ambiguous card display names in SPEC: {ambiguous}")
    for name, spec in SPEC.items():
        i = ids[name][0]
        for col, (base, up) in spec.items():
            k = COLUMNS.index(col)
            table[0, i, k] = base
            table[1, i, k] = up
    return table


def save(path=None):
    path = Path(path or HERE / f"card_facts_extra_{VERSION}.npy")
    table = build()
    np.save(path, table)
    meta = {"version": VERSION, "columns": COLUMNS, "spec": SPEC, "shape": list(table.shape),
            "source": "sim/include/constants/CardFacts.h + Silent card text"}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {path} {table.shape} ({len(COLUMNS)} columns, {sum(1 for c in SPEC)} cards)")
    return path


def load(path):
    path = Path(path)
    if not path.is_absolute():
        path = HERE / path
    table = np.load(path).astype(np.float32)
    n = len(native.CARD_NAMES)
    if table.shape[0] != 2 or table.shape[1] != n:
        raise ValueError(f"{path}: expected (2, {n}, columns), got {table.shape}")
    return table


if __name__ == "__main__":
    save(sys.argv[1] if len(sys.argv) > 1 else None)
