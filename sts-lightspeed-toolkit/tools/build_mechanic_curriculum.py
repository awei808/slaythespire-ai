"""Hand-designed single-mechanic enemy curriculum for Silent A20 combat training.

    python tools/build_mechanic_curriculum.py
    python verify/curriculum_mechanics_check.py --write-losses

Ten enemy mechanics from the self-play reflection are represented with two tight scenes each:
thorns, curl-up, enrage/rage, spore cloud, mode shift, ritual, thievery, sleep, slime split and
metallicize.  Every scene has a complete non-starter deck with raw enum card ids; the verifier
finds a low-HP correct line and requires random play to lose HP or lose the fight.

Row fields match the v3.1 curriculum rows plus ``mechanic`` (identifier) and ``tag``.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bindings"))
sys.path.insert(0, str(ROOT / "build" / "core" / "Release"))
from sts_rl import native  # noqa: E402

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
        CARD_RAW_ID[display] = next(raw for ident, raw in rows if ident == f"{display}_G")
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
SOURCE = "synthetic_mechanic_v1"


def deck(*items):
    """[(card, upgraded, copies)] -> list[(card, upgraded)]."""
    out = []
    for card, up, copies in items:
        out.extend([(card, int(up))] * int(copies))
    return out


THORNS_DECK = deck(
    ("Footwork", 1, 2), ("Leg Sweep", 1, 2), ("Backflip", 1, 2), ("Blur", 1, 2),
    ("Bouncing Flask", 1, 2), ("Deadly Poison", 1, 1), ("Catalyst", 1, 1),
    ("Noxious Fumes", 1, 1), ("Defend", 0, 1),
)
CURL_DECK = deck(
    ("Neutralize", 1, 1), ("Dagger Spray", 1, 2), ("All-Out Attack", 1, 1),
    ("Leg Sweep", 1, 1), ("Backflip", 1, 1), ("Defend", 0, 3), ("Strike", 0, 3),
)
ENRAGE_DECK = deck(
    ("Wraith Form", 1, 1), ("Predator", 1, 2), ("Skewer", 1, 2), ("Quick Slash", 1, 2),
    ("Defend", 0, 2), ("Leg Sweep", 0, 1), ("Neutralize", 1, 1),
)
SPORE_DECK = deck(
    ("Dagger Spray", 1, 2), ("All-Out Attack", 1, 2), ("Defend", 0, 2),
    ("Leg Sweep", 1, 1), ("Backflip", 1, 1), ("Neutralize", 1, 1),
    ("Strike", 0, 2), ("Predator", 1, 1),
)
RITUAL_DECK = deck(
    ("Predator", 1, 2), ("Skewer", 1, 1), ("Quick Slash", 1, 1),
    ("Leg Sweep", 1, 2), ("Backflip", 1, 2), ("Defend", 0, 5),
)
THIEF_DECK = deck(
    ("Predator", 1, 2), ("Quick Slash", 1, 1),
    ("Leg Sweep", 1, 2), ("Backflip", 1, 2), ("Defend", 0, 4),
)
SPLIT_DECK = deck(
    ("Dagger Spray", 1, 2), ("Blade Dance", 1, 2), ("Accuracy", 1, 2),
    ("All-Out Attack", 1, 2), ("Leg Sweep", 1, 2), ("Backflip", 1, 2),
    ("Defend", 0, 2),
)
LAGAVULIN_DECK = deck(
    ("Footwork", 1, 2), ("Noxious Fumes", 1, 2), ("Catalyst", 1, 2),
    ("Deadly Poison", 1, 2), ("Bouncing Flask", 1, 2), ("Leg Sweep", 1, 2),
    ("Backflip", 1, 2), ("Defend", 0, 3),
)
MODE_DECK = deck(
    ("Footwork", 1, 2), ("Leg Sweep", 1, 2), ("Backflip", 1, 2),
    ("Bouncing Flask", 1, 2), ("Catalyst", 1, 2), ("Deadly Poison", 1, 2),
    ("Noxious Fumes", 1, 1), ("Defend", 0, 2),
)

# (mechanic, encounter, deck, [(seed, measured correct-line hp loss), ...])
SPEC = [
    ("thorns", "Three Shapes", THORNS_DECK, [(2, 2), (6, 1)]),
    ("curl_up", "Two Louse", CURL_DECK, [(8, 0), (26, 0)]),
    ("enrage", "Gremlin Nob", ENRAGE_DECK, [(6, 3), (10, 3)]),
    ("spore_cloud", "Two Fungi Beasts", SPORE_DECK, [(1, 0), (10, 0)]),
    ("mode_shift", "The Guardian", MODE_DECK, [(1, 0), (2, 0)]),
    ("ritual", "Cultist", RITUAL_DECK, [(1, 0), (2, 0)]),
    ("thievery", "Looter", THIEF_DECK, [(6, 3), (12, 3)]),
    ("asleep", "Lagavulin", LAGAVULIN_DECK, [(1, 0), (2, 0)]),
    ("split", "Large Slime", SPLIT_DECK, [(1, 0), (3, 0)]),
    ("metallicize", "Lagavulin", LAGAVULIN_DECK, [(5, 0), (8, 0)]),
]
HP = 55


def make_row(mechanic, encounter, cards, seed, hp_loss):
    missing = [n for n, _ in cards if n not in CARD_RAW_ID]
    if missing:
        raise KeyError(f"{mechanic}: unknown cards {missing}")
    if encounter not in ENC:
        raise KeyError(f"{mechanic}: unknown encounter {encounter}")
    return {
        "seed": int(seed), "ascension": 20, "floor": 1, "act": 1,
        "hp": HP, "max_hp": HP, "gold": 100, "character": "SILENT",
        "room": ROOM["MONSTER"], "encounter": ENC[encounter],
        "deck": [[CARD_RAW_ID[n], up] for n, up in cards],
        "relics": [[RELIC_RAW_ID["Ring Of The Snake"], 0]],
        "potions": [], "human_hp_loss": float(hp_loss), "human_potions": 0,
        "source": SOURCE, "focus": mechanic, "mechanic": mechanic,
        "tag": f"{mechanic}-{seed}",
    }


def build_all():
    return [make_row(mech, enc, cards, seed, loss)
            for mech, enc, cards, scenes in SPEC for seed, loss in scenes]


def main():
    rows = build_all()
    out = ROOT.parent / "data" / "sts_human" / "synthetic_mechanic_v1.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"wrote {len(rows)} scenarios ({len({r['mechanic'] for r in rows})} mechanics) -> {out} sha256 {h}")


if __name__ == "__main__":
    main()
