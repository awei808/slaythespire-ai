"""The jar-generated card definitions (`crates/sts-generated/src/cards.rs`), read as text.

The env's static `card_meta` table has each card's base numbers and base target, but not the
target after an upgrade (Blind and Trip change theirs). The encoding spec looks type and target up
per (card, upgraded), so the featurizer and the spec's table generator both read the generated
definitions through this one parser. Standard library only.
"""

from __future__ import annotations

import os
import re

# python/sts_train/encoding/card_defs.py -> the repository root
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CARDS_RS = os.path.join(ROOT, "crates", "sts-generated", "src", "cards.rs")

# Rust `CardTarget` variant -> the name in the schema's `card_target` enum.
TARGET_ENUM = {
    "Enemy": "ENEMY",
    "AllEnemy": "ALL_ENEMY",
    "Self_": "SELF",
    "None": "NONE",
    "SelfAndEnemy": "SELF_AND_ENEMY",
    "All": "ALL",
}

_DEF = re.compile(r"/// `([^`]+)` \(`([^`]+)`\)\npub const \w+: CardDef = CardDef \{(.*?)\n\};", re.S)


def card_defs(path: str = CARDS_RS) -> dict[str, dict]:
    """Java card id -> ``{class, name, card_type, rarity, color, base, upgraded}``; ``name`` is the
    display name (``cardStrings.NAME``: the id ``Wireheading`` is named Foresight); ``base`` and
    ``upgraded`` hold ``cost``, ``base_damage``, ``base_block``, ``base_magic_number`` (-1 where
    the card does not set one), ``target`` (the Rust variant name) and ``flags``."""
    with open(path, encoding="utf-8") as f:
        src = f.read()
    out = {}
    for java_id, cls, body in _DEF.findall(src):
        d = {"class": cls, "name": re.search(r'\bname: "([^"]*)"', body).group(1)}
        for k in ("card_type", "rarity", "color"):
            d[k] = re.search(k + r": \w+::(\w+)", body).group(1)
        for which in ("base", "upgraded"):
            b = re.search(which + r": CardStats \{(.*?)\n    \}", body, re.S).group(1)
            st = {
                k: int(re.search(k + r": (-?\d+)", b).group(1))
                for k in ("cost", "base_damage", "base_block", "base_magic_number")
            }
            st["target"] = re.search(r"target: CardTarget::(\w+)", b).group(1)
            st["flags"] = int(re.search(r"flags: 0x([0-9a-fA-F]+)", b).group(1), 16)
            d[which] = st
        out[java_id] = d
    if not out:
        raise RuntimeError(f"no card definitions found in {path}")
    return out
