"""Hand-authored data of the encoding spec (docs/encoding/encoding.tex).

`docs/encoding/gen_tables.py` turns this into the LaTeX tables and checks it against the newest
schema golden (`python/sts_env/tests/golden/schema_v<major>.<minor>.json`): every observation column is either encoded
by a feature below or listed in `NOT_ENCODED`. The model (`inventory.py`, `featurizer.py`) imports
the same file, so the document and the model cannot drift. Standard library only.

Six layers: the combat encoding (drafts 1 to 6: `TOKEN_TYPES`, `FEATURES`), which is the model of
every combat run and changes only at a switch point (draft 16, below); the out-of-combat tokens of draft 7
(`META_TOKEN_TYPES`, `META_FEATURES`, the "meta" switch of the encoding config): the run scalars
on GLOBAL, the OPTION and MAPNODE tokens, the card rows' price and bottle, CHOOSE_OPTION actions;
draft 8's history scalars on GLOBAL (`HISTORY_FEATURES`, the "history" switch, on top of
meta; schema 1.11); draft 9's later acts (`ACTS_FEATURES`, the "acts" switch, on top of any
of them; schema 1.13): the act on GLOBAL and a power's held card on POWER; and draft 10's final
act (`FINAL_FEATURES`, the "final" switch, on top of any of them; schema 1.16): the keys on GLOBAL,
the facing on PLAYER, the burning elite on MAPNODE and MAP options, a reward item's key link; and
draft 11's map paths (`PATHS_TOKEN_TYPES`, `PATHS_FEATURES`, the "paths" switch, on top of meta and
final; schema 1.19): the ROOM token, a MAP option's destination's paths, no MAPNODE tokens, and at
schema 1.20 its Wing Boots columns (`WING_FEATURES`, resolved from the schema); and draft 12's draw
odds (`DRAW_FEATURES`, the "draw" switch, on top of any of them; schema 1.21): the draw-pile odds on
CARD and the next turn's sampled hands on PLAYER; and draft 13's thieves' escrow (`GOLD_FEATURES`,
the "gold" switch, on top of any of them; schema 1.24): a thief's escrow and the escrow at risk of
its escape on MONSTER. With a switch off the inventory is the previous draft's to the row. And draft 14's S tokens (`S_TOKEN_TYPES`, `S_FEATURES`, the "s" switch, on top of paths; no schema
change: the `preview` array is trainer-side, docs/research/2026-10-31-s-build-brief.md section A): one
token per row of the preview of a legal action, the engine's consequences of playing it, read by the
entity/action network's per-action stage alone (`encoding/v2.py`). And draft 15's map route
(`ROUTE_FEATURES`, the "route" switch, on top of paths; schema 1.26): P(r)'s 26 route columns as
number keys, and the root (`paths` row 0 before an act's first map click) read through a map of its
own on the ROOM token. And draft 16, the switch (schema 2.0; no switch of its own: part of `TOKEN_TYPES`,
`FEATURES` and the typed effects, with a migration by name for every checkpoint of before): the other
characters. The token type ORB (one per orb slot), the character, the stance and the orb slots on PLAYER,
the last card's type and three counters of the fight on GLOBAL, a power as a select's opener, and typed
effects for every card id (`CARD_EFFECTS` over the whole vocabulary, twelve more keys, ten more flags).
"""

from __future__ import annotations

# --------------------------------------------------------------------------------------------
# Knot classes of the piecewise-linear number encoder (spec §2.2). A class is its knot list
# b_0 < b_1 < ... < b_T; a value at or below b_0 encodes as the zero vector.
# --------------------------------------------------------------------------------------------
KNOTS: dict[str, list[float]] = {
    # counts: energy, cost, hits, upgrades, copies in a group, select min/max/picked, ...
    "C": [*range(0, 11), 12, 15, 20, 30, 50, 99],
    # turn counters
    "T": [*range(0, 16), 20, 30, 50, 100, 200],
    # pile sizes
    "P": [*range(0, 21), 25, 30, 40, 50, 75, 100, 200],
    # quantities: hit points, block and damage, on one shared number line (SHARED below). Every
    # integer to 40 (Act 1's largest single hits: Slime Boss 35/38, The Guardian 32/36), coarser above
    "Q": [*range(0, 41), 45, 50, 55, 60, 70, 80, 90, 100, 120, 140, 160, 180, 200, 250, 300, 400, 600, 999],
    # power amounts and other stacks (used signed: one table per sign)
    "S": [*range(0, 16), 20, 25, 30, 40, 50, 75, 100, 150, 200, 300, 500, 999],
    # relic counters: -2 (Ancient Tea Set charged), -1 (no counter), then counts
    "R": [*range(-2, 11), 15, 20, 30, 50, 100, 999],
    # fractions in [0, 1]
    "F": [i / 10 for i in range(0, 11)],
    # ascension level
    "A": [*range(0, 21)],
    # gold and prices (draft 7): every integer to 10, then the game's price steps (a card 45-150,
    # a relic 150-300, a potion 50-100, a removal 75 rising by 25); gold tops out at 999
    "G": [*range(0, 11), 12, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 75, 80, 90, 100, 110, 120, 130, 140, 150, 175, 200, 250, 300, 350, 400, 500, 600, 800, 999],
    # floors (draft 7): every floor of Act 1 (1-16, the boss on 16), coarser through Acts 2-3
    "L": [*range(0, 18), 20, 25, 30, 35, 40, 45, 50, 55, 60],
    # the `?` room's chances in percent (draft 8; the per-mille column divided by 10, exact: every
    # reachable chance is a multiple of 10 per mille): a knot every 10, the monster chance's step;
    # each outcome's odds are linear in its chance (its share of the roll's 100 slots), so the
    # segments lose nothing; at 100 the monster share is the whole table
    "V": [*range(0, 101, 10)],
    # cardBlizzRandomizer (draft 8): its range, -40 (the floor) to 5 (the start, and after a rare),
    # a knot every 5; the rarity roll is random(99) + this offset against the room's bands (rare
    # below 3 in a hallway, 10 at an elite), so below the band each -1 moves one point of a
    # reward card's odds from common to rare: piecewise linear, as the encoding is
    "B": [*range(-40, 6, 5)],
    # blizzardPotionMod (draft 8): the potion drop chance is 40 + this, clamped to 0..100, so a
    # knot every 10 over -40..60, where it moves the chance; beyond, the chance is 0 or 100
    "D": [*range(-40, 61, 10)],
    # the map's paths (draft 11): a node's edges to the boss and the counts of room types on its
    # paths, every integer to 16 (an act's rows, the boss one past the last; a count saturates at
    # the last knot)
    "M": [*range(0, 17)],
    # the draw odds in percent (draft 12; `cards_draw` / 100, rounded): the fractions' knots (F's,
    # one every 0.1) on the integer percent, so a probability is a row like every other number and
    # the CARD tokens' bags stay integers (a fraction slot would turn off their deduplication)
    "O": [*range(0, 101, 10)],
}
KNOT_NOTES = {
    "C": "small counts",
    "T": "turn counters",
    "P": "pile sizes",
    "Q": "HP, block, damage",
    "S": "stacks (signed)",
    "R": "relic counters",
    "F": "fractions",
    "A": "ascension",
    "G": "gold, prices (draft 7)",
    "L": "floors (draft 7)",
    "V": "? chances, percent (draft 8)",
    "B": "card rarity offset (draft 8)",
    "D": "potion drop modifier (draft 8)",
    "M": "map paths: distances, counts (draft 11)",
    "O": "draw odds, percent (draft 12)",
}

# Knot classes whose keys share one number line (spec §2.2): one code table Z_c of
# T x SHARED[c] for the class, and a d x SHARED[c] projection per key. Every other class gives
# each key a full T x d table of its own.
SHARED: dict[str, int] = {"Q": 32}

# --------------------------------------------------------------------------------------------
# Token types (the "category bias" table E_type).
# --------------------------------------------------------------------------------------------
# The combat list. A type's code is its index in `inventory.token_types(meta=True, paths=True, s=True)` (this list, then
# META_TOKEN_TYPES, PATHS_TOKEN_TYPES, S_TOKEN_TYPES), while E_type has only the rows of a checkpoint's own switches. So
# a type every configuration has belongs here: draft 16's ORB is the tenth combat type, code 9, and OPTION, MAPNODE,
# ROOM and S each moved up by one (10, 11, 12, 13). Appended after S it would have had code 13 in the kept networks'
# 13-row table (`s` off): the row after the table's last. The switch migration maps E_type's rows by type name.
TOKEN_TYPES = ["GLOBAL", "VALUE", "PLAYER", "MONSTER", "CARD", "POWER", "RELIC", "POTION", "ACTION", "ORB"]
# The order of the tokens in a sample, over every type of every switch (a type a configuration lacks is skipped; with
# `paths` there is a ROOM token and no MAPNODE token). It is not the code order: ACTION, code 8, follows the state's
# tokens. Draft 16 puts ORB after POTION, with the tokens of the combat state (the switch design's default, its question
# Q2). Every hand-written copy of this order follows it: the featurizer's `exists` and `add(...)` sequence, its host
# twin (`envsizes.HostSizes`), the env's counts (`derive.rs`), the numpy port's `encode`.
TOKEN_ORDER = ["GLOBAL", "VALUE", "PLAYER", "MONSTER", "CARD", "POWER", "RELIC", "POTION", "ORB", "OPTION", "ROOM", "MAPNODE", "ACTION",
               "S"]
# The types whose tokens are rows of one observation table: the table, the column that is nonzero on a row with a token,
# and the env's `counts` column that holds the sample's number of them (ROOM, MAPNODE, ACTION and S have rules of their
# own: `featurizer.Featurizer.exists`).
TOKEN_ROWS = {
    "MONSTER": ("monsters", "monster_id", "monster"),
    "CARD": ("cards", "card_id", "card"),
    "POWER": ("powers", "power_id", "power"),
    "RELIC": ("relics", "relic_id", "relic"),
    "POTION": ("potions", "slot_exists", "potion"),
    "ORB": ("orbs", "orb_id", "orb"),
    "OPTION": ("options", "kind", "option"),
}
# GLOBAL's sel_source_id: the identity table a select's opener is looked up in, by `scalars.select_source_kind` (a kind
# not named reads no identity). Draft 16 adds POWER (schema 2.0: Well-Laid Plans' retain, Tools of the Trade's discard,
# Foresight's scry), whose id is the power id + 1 as in `powers.power_id`.
SEL_SOURCE_TABLES = {"CARD": "E_card", "RELIC": "E_relic", "POTION": "E_potion", "POWER": "E_power"}

# --------------------------------------------------------------------------------------------
# Features. One entry per summand of a token:
#   (token, name, source, kind, arg, note)
# kind: CAT  categorical embedding, arg = (table, rows)
#       NUM  piecewise-linear number, arg = knot class; "NUM±" is the signed variant
#       FLAG boolean, one row of the flag table
#       ID   identity embedding looked up in an entity table, arg = (table, rows)
# source: "table.column" of the observation, or "derived: ..." for a value computed in Python
#         from public columns, or "static: ..." for a per-id constant.
# --------------------------------------------------------------------------------------------
F = []


def feat(token, name, source, kind, arg, note=""):
    F.append((token, name, source, kind, arg, note))


# ---- GLOBAL (the readout token) ------------------------------------------------------------
feat("GLOBAL", "decision_kind", "scalars.decision_kind", "CAT", ("E_dk", 32), "turn, hand select, pile select, card choice")
feat("GLOBAL", "sel_source_kind", "scalars.select_source_kind", "CAT", ("E_selkind", 16), "what opened the select: card, relic or potion")
feat("GLOBAL", "sel_source_id", "scalars.select_source_id", "ID", ("E_card / E_relic / E_potion / E_power", 0), "the opener's identity, in the table its kind names (SEL_SOURCE_TABLES; draft 16: a power's, for a select a power's hook opens)")
feat("GLOBAL", "sel_purpose", "scalars.select_purpose", "CAT", ("E_purpose", 16), "exhaust, upgrade, to hand, to draw top, ...")
feat("GLOBAL", "sel_min", "scalars.select_min", "NUM", "C")
feat("GLOBAL", "sel_max", "scalars.select_max", "NUM", "C", "99 means any number")
feat("GLOBAL", "sel_picked", "scalars.select_picked", "NUM", "C")
feat("GLOBAL", "sel_any_number", "scalars.select_any_number", "FLAG", None)
feat("GLOBAL", "sel_can_cancel", "scalars.select_can_cancel", "FLAG", None)
feat("GLOBAL", "sel_can_pick_zero", "scalars.select_can_pick_zero", "FLAG", None)
feat("GLOBAL", "skip_meaning", "scalars.skip_meaning", "CAT", ("E_skip", 8))
feat("GLOBAL", "turn", "scalars.turn", "NUM", "T")
feat("GLOBAL", "no_progress", "scalars.no_progress_turns", "NUM", "T", "turns since the combat last made progress; the env's stall rule ends it as a loss at 20")
feat("GLOBAL", "cards_played", "scalars.cards_played_this_turn", "NUM", "C", "Velvet Choker, Normality, Panache")
feat("GLOBAL", "attacks_played", "scalars.attacks_played_this_turn", "NUM", "C")
feat("GLOBAL", "discarded", "scalars.discarded_this_turn", "NUM", "C")
feat("GLOBAL", "hand_size", "scalars.hand_size", "NUM", "C")
feat("GLOBAL", "draw_size", "scalars.draw_size", "NUM", "P")
feat("GLOBAL", "discard_size", "scalars.discard_size", "NUM", "P")
feat("GLOBAL", "exhaust_size", "scalars.exhaust_size", "NUM", "P")
feat("GLOBAL", "frozen_eye", "scalars.frozen_eye", "FLAG", None, "draw order is public")
feat("GLOBAL", "runic_dome", "scalars.runic_dome", "FLAG", None, "intents are hidden")
feat("GLOBAL", "room_kind", "scalars.room_kind", "CAT", ("E_room", 16), "monster, elite or boss room")
feat("GLOBAL", "ascension", "scalars.ascension", "NUM", "A")
feat("GLOBAL", "overflow", "scalars.obs_overflow", "FLAG", None, "set when the value is above 0: some rows were dropped")

# ---- PLAYER ----------------------------------------------------------------------------------
feat("PLAYER", "hp", "scalars.hp", "NUM", "Q")
feat("PLAYER", "max_hp", "scalars.max_hp", "NUM", "Q")
feat("PLAYER", "hp_frac", "derived: hp / max_hp", "NUM", "F")
feat("PLAYER", "block", "scalars.block", "NUM", "Q")
feat("PLAYER", "energy", "scalars.energy", "NUM", "C")
feat("PLAYER", "energy_master", "scalars.energy_master", "NUM", "C", "energy per turn")
feat("PLAYER", "potion_slots", "scalars.potion_slots", "NUM", "C")
feat("PLAYER", "hp_lost_combat", "scalars.hp_lost_this_combat", "NUM", "Q")
feat("PLAYER", "dmg_taken_combat", "scalars.damage_taken_this_combat", "NUM", "Q")
feat("PLAYER", "incoming", "derived: sum over monsters of intent_dmg x intent_hits", "NUM", "Q", "summary hint; 0 under Runic Dome")
feat("PLAYER", "incoming_net", "derived: max(incoming - block, 0)", "NUM", "Q", "summary hint")

# ---- MONSTER (one token per row with monster_id != 0) ---------------------------------------
feat("MONSTER", "monster_id", "monsters.monster_id", "ID", ("E_monster", 128))
feat("MONSTER", "hp", "monsters.hp", "NUM", "Q")
feat("MONSTER", "max_hp", "monsters.max_hp", "NUM", "Q")
feat("MONSTER", "hp_frac", "derived: hp / max_hp", "NUM", "F")
feat("MONSTER", "block", "monsters.block", "NUM", "Q")
feat("MONSTER", "hp_block", "derived: hp + block", "NUM", "Q", "summary hint")
feat("MONSTER", "intent", "monsters.intent", "CAT", ("E_intent", 24), "HIDDEN under Runic Dome")
feat("MONSTER", "intent_dmg", "monsters.intent_dmg", "NUM", "Q", "per hit, as displayed")
feat("MONSTER", "intent_hits", "monsters.intent_hits", "NUM", "C")
feat("MONSTER", "intent_total", "derived: intent_dmg x intent_hits", "NUM", "Q", "summary hint")
feat("MONSTER", "last_move_1", "monsters.last_move_1", "ID", ("E_move1", 1024), "most recent executed move; one table per lag")
feat("MONSTER", "last_move_2", "monsters.last_move_2", "ID", ("E_move2", 1024))
feat("MONSTER", "last_move_3", "monsters.last_move_3", "ID", ("E_move3", 1024))
feat("MONSTER", "turns_taken", "monsters.turns_taken", "NUM", "T")
feat("MONSTER", "aux0", "monsters.aux0", "NUM", "S", "Hexaghost lit orbs, Guardian open, Red Slaver used Entangle; 1.13: Champ threshold reached, Bronze Automaton turns since its Hyper Beam, Bronze Orb used Stasis, The Collector used its Mega Debuff; 1.15: Giant Head countdown (count), Awakened One phase (form1), Time Eater used Haste, Writhing Mass used Implant; 1.16: Corrupt Heart buffs taken (buffCount)")
feat("MONSTER", "aux1", "monsters.aux1", "NUM", "S", "Guardian mode-shift threshold; 1.13: Champ Defensive Stances chosen (forgeTimes)")
feat("MONSTER", "half_dead", "monsters.half_dead", "FLAG", None)
feat("MONSTER", "dying", "monsters.dying", "FLAG", None)
feat("MONSTER", "escaping", "monsters.escaping", "FLAG", None)
feat("MONSTER", "minion", "monsters.minion", "FLAG", None)
feat("MONSTER", "card_targetable", "monsters.card_targetable", "FLAG", None)
feat("MONSTER", "potion_targetable", "monsters.potion_targetable", "FLAG", None)
feat("MONSTER", "list_pos", "monsters.list_pos", "NUM", "C", "position in the game's monster list")
feat("MONSTER", "spawn", "monsters.spawn", "NUM", "C", "spawn rank within the combat")

# ---- CARD (one token per row with card_id != 0): placement part ------------------------------
feat("CARD", "loc", "cards.loc", "CAT", ("E_loc", 16), "hand, draw, discard, exhaust, in play, ...")
feat("CARD", "group", "cards.group", "CAT", ("E_grp", 16), "a GRID row's source pile (an out-of-combat grid over new cards, The Library's: OFFER_GRID, loc 14 from schema 1.14); 0 otherwise (an OFFER_REWARD row's reward item is a relation, draft 7)")
feat("CARD", "count", "cards.count", "NUM", "C", "copies in a grouped pile row")
feat("CARD", "pos_known", "cards_b.pos_known", "FLAG", None, "a draw-pile card at a public position")
feat("CARD", "pos", "cards.pos", "NUM", "C", "encoded as pos + 1 on pos_known rows only (1 = top of the draw pile)")
feat("CARD", "playable_now", "cards_b.playable_now", "FLAG", None)
feat("CARD", "eligible", "cards_b.eligible", "FLAG", None, "a legal action refers to this row")
feat("CARD", "selected", "cards_b.selected", "FLAG", None, "already picked in the open select")

# ---- card content C(r): shared by CARD tokens and by ACTION tokens that refer to a card ------
feat("CONTENT", "card_id", "cards.card_id", "ID", ("E_card", 512))
feat("CONTENT", "upgrade_delta", "cards.upgrades", "ID", ("Delta_card", 512), "added when upgrades > 0; starts at zero")
feat("CONTENT", "upgrades", "cards.upgrades", "NUM", "C", "the shared upgraded signal; Searing Blow's level")
feat("CONTENT", "type", "static: card_meta.type", "CAT", ("E_ctype", 8), "attack, skill, power, status, curse")
feat("CONTENT", "target", "static: card_meta.target", "CAT", ("E_ctarget", 8), "enemy, all enemies, self, ...")
feat("CONTENT", "cost_kind", "derived: cost = -1 is X, cost = -2 is unplayable", "CAT", ("E_costkind", 3), "normal, X, unplayable")
feat("CONTENT", "cost_now", "cards.cost_for_turn", "NUM", "C", "max(value, 0)")
feat("CONTENT", "cost", "cards.cost", "NUM", "C", "max(value, 0); the cost for the rest of the combat")
feat("CONTENT", "cost_modified", "cards_b.cost_modified", "FLAG", None)
feat("CONTENT", "cost_modified_turn", "cards_b.cost_modified_for_turn", "FLAG", None)
feat("CONTENT", "free_once", "cards_b.free_to_play_once", "FLAG", None)
feat("CONTENT", "ethereal", "cards_b.ethereal", "FLAG", None)
feat("CONTENT", "exhaust", "cards_b.exhaust", "FLAG", None)
feat("CONTENT", "retain", "cards_b.retain", "FLAG", None)
feat("CONTENT", "innate", "cards_b.innate", "FLAG", None)
feat("CONTENT", "effects", "cards.base_damage, cards.base_block, cards.magic", "NUM", "per key", "the typed effects of the card-effect table")
feat("CONTENT", "dmg_live", "cards.damage", "NUM", "Q", "displayed damage; HAND and LIMBO rows of cards with a dmg effect")
feat("CONTENT", "blk_live", "cards.block", "NUM", "Q", "displayed block; HAND and LIMBO rows of cards with a block effect")

# ---- POWER (one token per row with power_id != 0) -------------------------------------------
feat("POWER", "side", "powers.owner", "CAT", ("E_side", 2), "the player's or a monster's; which monster is the creature relation's job")
feat("POWER", "power_id", "powers.power_id", "ID", ("E_power", 256))
feat("POWER", "amount", "powers.amount", "NUM±", "S", "stacks or turns; -1 for powers without a number")
feat("POWER", "amount2", "powers.amount2", "NUM±", "S", "the tooltip's second number: Combust's HP loss, Panache's and The Bomb's damage")
feat("POWER", "just_applied", "powers.just_applied", "FLAG", None, "Vulnerable, Weak, Frail: will not tick down this round")
feat("POWER", "power_type", "powers.power_type", "CAT", ("E_ptype", 4), "buff or debuff")

# ---- RELIC (one token per row with relic_id != 0) -------------------------------------------
feat("RELIC", "relic_id", "relics.relic_id", "ID", ("E_relic", 256))
feat("RELIC", "counter", "relics.counter", "NUM", "R")
feat("RELIC", "used_up", "relics.used_up", "FLAG", None)
feat("RELIC", "grayscale", "relics.grayscale", "FLAG", None)
feat("RELIC", "aux0", "relics.aux0", "NUM", "S", "Art of War: energy next turn; Necronomicon: armed")
feat("RELIC", "aux1", "relics.aux1", "NUM", "S", "unused so far")

# ---- POTION (one token per row with slot_exists) ---------------------------------------------
feat("POTION", "potion_id", "potions.potion_id", "ID", ("E_potion", 64), "0 = empty slot")
feat("POTION", "potency", "potions.potency", "NUM", "S")
feat("POTION", "can_use_now", "potions.can_use_now", "FLAG", None)
feat("POTION", "target_required", "potions.target_required", "FLAG", None)
feat("POTION", "can_discard", "potions.can_discard", "FLAG", None)

# ---- ACTION (one token per legal action) ----------------------------------------------------
feat("ACTION", "verb", "layout.verb", "CAT", ("E_verb", 8), "END_TURN, PLAY, USE_POTION, DISCARD_POTION, SELECT_CARD, CONFIRM, SKIP")
feat("ACTION", "card content", "layout.src_row (cards)", "ID", ("C(r)", 0), "PLAY and SELECT_CARD: the content of the card row")
feat("ACTION", "potion content", "layout.src_row (potions)", "ID", ("E_potion + potency", 0), "USE_POTION and DISCARD_POTION")
feat("ACTION", "targeted", "layout.tgt_row", "FLAG", None, "set when the action names a monster row; the row itself is the creature relation's job")
feat("ACTION", "hover_dmg", "hand_dmg[h, t]", "NUM", "Q", "PLAY with a target: damage per hit against it, as the UI shows on hover")
feat("ACTION", "target_left", "derived: max(hp_t + block_t - hits x hand_dmg[h, t], 0)", "NUM", "Q", "summary hint: what the target keeps")
feat("ACTION", "lethal", "derived: target_left = 0", "FLAG", None, "summary hint")
feat("ACTION", "sel_purpose", "scalars.select_purpose", "CAT", ("E_purpose", 16), "SELECT_CARD and CONFIRM")
feat("ACTION", "sel_loc", "cards.loc of the row", "CAT", ("E_loc", 16), "SELECT_CARD: where the card is")
feat("ACTION", "skip_meaning", "scalars.skip_meaning", "CAT", ("E_skip", 8), "SKIP")

# ---- Draft 16 (the switch: schema 2.0, the other characters; docs/research/2026-11-22-multichar/switch section 2) ----
# No switch of its own: these are features of the one encoder, appended after every feature of drafts 1 to 6 (each
# token's own features above keep their names and order), so their tables and keys come after the combat ones and before
# every draft layer's. A checkpoint of before is migrated once, by name (`sts_train.migrate_switch`): E_char and
# E_lasttype start at zero (an Ironclad state indexes them), the new number keys at zero, E_orb and E_stance at their
# initial values (no Ironclad state reaches them: no orb slot, the Neutral stance). Each new column is written at combat
# decisions and is 0 elsewhere; `character` at every decision.
# GLOBAL: what the last card, the Mantra and the channelled orbs leave behind (the cards that read each are in the notes).
feat("GLOBAL", "last_card_type", "scalars.last_card_type", "CAT", ("E_lasttype", 8), "the type of the last card played this combat (Follow-Up, Crush Joints, Sash Whip and Sanctity read it); 0 before the fight's first card; a table of its own, not E_ctype: one table per role")
feat("GLOBAL", "mantra_gained", "scalars.mantra_gained", "NUM", "S", "Mantra gained this combat (Brilliance's damage); the Mantra held is a POWER token")
feat("GLOBAL", "frost_channeled", "scalars.frost_channeled", "NUM", "C", "Frost orbs channelled this combat (Blizzard's damage)")
feat("GLOBAL", "lightning_channeled", "scalars.lightning_channeled", "NUM", "C", "Lightning orbs channelled this combat (Thunder Strike's hits)")
# PLAYER: who plays, the stance and the orb slots.
feat("PLAYER", "character", "scalars.character", "CAT", ("E_char", 8), "the character: 1 IRONCLAD, 2 THE_SILENT, 3 DEFECT, 4 WATCHER; written at every decision of the episode, never 0")
feat("PLAYER", "stance", "scalars.stance", "CAT", ("E_stance", 8), "1 CALM, 2 WRATH, 3 DIVINITY; 0 is NEUTRAL and adds nothing")
feat("PLAYER", "orb_slots", "derived: the count of orbs rows with orb_id != 0", "NUM", "C", "the player's orb slots, empty ones included; 0 for a character without orbs and out of combat")
# ORB (one token per `orbs` row with orb_id != 0: an empty slot is a token too, since free slots are what a channel
# fills). Its creature is the player, so beta_same ties it to PLAYER and to the player's powers (Focus, Electro, Loop);
# it has no source: no action names an orb.
feat("ORB", "orb_id", "orbs.orb_id", "ID", ("E_orb", 8), "Lightning, Frost, Dark, Plasma, or Empty (an id of its own); 0 = no slot in this row")
feat("ORB", "slot", "derived: the orbs row + 1", "NUM", "C", "1 = the orb evoked next (row 0); the tokens are a set, so the order is a feature")
feat("ORB", "passive", "orbs.passive", "NUM", "Q", "the passive amount as displayed, after Focus: damage, block or energy (the identity says which)")
feat("ORB", "evoke", "orbs.evoke", "NUM", "Q", "the evoke amount as displayed (Dark's grown damage is here)")

FEATURES = F

# --------------------------------------------------------------------------------------------
# Draft 7: out-of-combat tokens (M3; notes/archive/m3.review.md items 5 and 12, DESIGN §6-§7). Behind the
# encoding config's `meta` switch (off: draft 6 to the row; on under `--reward act`). The
# `options` table's columns mean different things per `options.kind` (DESIGN §7.4: EVENT, NEOW
# and MAP are the design's; the rest is this file's reading, the contract the env's act episodes
# write to, track G2): a source "options.p0 [MAP]" is column p0 of a row whose kind is MAP. A
# categorical from an enum or id column holds ordinal + 1 (0 = none, the zero row), as the
# schema does everywhere; the map's x and y are stored as x + 1 and y + 1 for the same reason
# (the boss node is Java's (-1, 15): its x adds nothing, its y = 15 names it).
# --------------------------------------------------------------------------------------------
META_TOKEN_TYPES = ["OPTION", "MAPNODE"]

MF = []


def feat_meta(token, name, source, kind, arg, note=""):
    MF.append((token, name, source, kind, arg, note))


# ---- GLOBAL: the run scalars ----------------------------------------------------------------
feat_meta("GLOBAL", "gold", "scalars.gold", "NUM", "G")
feat_meta("GLOBAL", "deck_size", "scalars.deck_size", "NUM", "P", "the master deck's cards")
feat_meta("GLOBAL", "floor", "scalars.floor", "NUM", "L", "0 at Neow, 16 at Act 1's boss")
feat_meta("GLOBAL", "act_boss", "scalars.act_boss_id", "ID", ("E_encounter", 128), "the act's boss, an encounter id")
feat_meta("GLOBAL", "event", "scalars.event_id", "ID", ("E_event", 128), "the event of the room, 0 outside events")
feat_meta("GLOBAL", "event_screen", "scalars.event_screen", "NUM", "C", "the event's page")
feat_meta("GLOBAL", "purge_cost", "scalars.purge_cost", "NUM", "G", "the shop's card-removal price")

# ---- CARD: placement out of combat -------------------------------------------------------------
feat_meta("CARD", "price", "cards.price", "NUM", "G", "OFFER_SHOP rows only (stale elsewhere)")
feat_meta("CARD", "bottled", "cards_b.bottled", "FLAG", None, "held by a Bottled relic")

# ---- OPTION (one token per options row with kind != 0) ---------------------------------------
# Placement: whether the button is enabled. Content O(r): the kind and the rest, read per kind;
# the same function serves the CHOOSE_OPTION action that refers to the row (so an action knows
# what it chooses, as a PLAY knows its card). A slot not named for a kind is not read for that kind.
feat_meta("OPTION", "enabled", "options.enabled", "FLAG", None, "the button is enabled (placement, not in O(r))")
feat_meta("OPTION", "kind", "options.kind", "CAT", ("E_okind", 16), "O(r) starts with the kind: map node, event or Neow option, reward item, shop relic/potion/purge, campfire option, boss relic, chest, Singing Bowl, Match and Keep slot")
feat_meta("OPTION", "map_x", "options.p0 [MAP]", "CAT", ("E_mapx", 8), "x + 1 (0..7); the boss node's x = -1 adds nothing")
feat_meta("OPTION", "map_y", "options.p1 [MAP]", "CAT", ("E_mapy", 24), "y + 1 (1..16); the boss node is y = 15")
feat_meta("OPTION", "map_symbol", "options.p2 [MAP]", "CAT", ("E_room", 16), "the node's room symbol (EMERALD, schema 1.16's burning elite, reads as ELITE under draft 10)")
feat_meta("OPTION", "event", "options.content_id [EVENT]", "ID", ("E_event", 128), "the event")
feat_meta("OPTION", "ev_label", "options.p0 [EVENT]", "CAT", ("E_evlabel", 24), "the option's index into the event's OPTIONS strings; 0 is a label, so every row is learned")
feat_meta("OPTION", "ev_p1", "options.p1 [EVENT]", "NUM", "G", "whitelisted parameters (a price, an amount, an HP cost): the event and label say which")
feat_meta("OPTION", "ev_p2", "options.p2 [EVENT]", "NUM", "G")
feat_meta("OPTION", "ev_p3", "options.p3 [EVENT]", "NUM", "G")
feat_meta("OPTION", "neow", "options.content_id [NEOW]", "ID", ("E_neow", 24), "NeowRewardType ordinal + 1")
feat_meta("OPTION", "neow_drawback", "options.p0 [NEOW]", "ID", ("E_neowdb", 8), "NeowRewardDrawback ordinal + 1 (NONE is row 1, a row of its own); p1, the button slot, is not read")
feat_meta("OPTION", "neow_cost", "options.p2 [NEOW]", "NUM", "Q", "the drawback's number: the max HP lost or the damage taken (schema 1.10)")
feat_meta("OPTION", "neow_amount", "options.p3 [NEOW]", "NUM", "G", "the reward's number: the max HP or the gold gained (schema 1.10)")
feat_meta("OPTION", "reward_type", "options.content_id [REWARD]", "CAT", ("E_rewtype", 8), "RewardItem.RewardType ordinal + 1: card, gold, relic, potion, stolen gold, the two keys")
feat_meta("OPTION", "gold", "options.p0 [REWARD]", "NUM", "G", "the gold of a GOLD or STOLEN_GOLD item")
feat_meta("OPTION", "relic", "options.p1 [REWARD]; options.content_id [SHOP_RELIC, BOSS_RELIC]; options.p5 [EVENT, options.p4 = RELIC]", "ID", ("E_relic", 256), "the relic offered, or an event's button names")
feat_meta("OPTION", "potion", "options.p2 [REWARD]; options.content_id [SHOP_POTION]; options.p5 [EVENT, options.p4 = POTION]", "ID", ("E_potion", 64), "the potion offered, or an event's button names (We Meet Again)")
feat_meta("OPTION", "card", "options.content_id [MATCH_SLOT]; options.p5 [EVENT, options.p4 = CARD]", "ID", ("E_card", 512), "a Match and Keep slot's revealed card (0 while never revealed), or the card an event's button names (We Meet Again)")
feat_meta("OPTION", "card_upgrades", "options.p1 [MATCH_SLOT]; options.p6 [EVENT]", "NUM", "C", "that card's upgrades (schema 1.10)")
feat_meta("OPTION", "encounter", "options.p5 [EVENT, options.p4 = ENCOUNTER]", "ID", ("E_encounter", 128), "the encounter an event's text names for the button that leads to it (Dead Adventurer's elite)")
feat_meta("OPTION", "price", "options.p0 [SHOP_RELIC, SHOP_POTION, SHOP_PURGE, SHOP]", "NUM", "G", "the shop's price (the merchant's: the purge cost)")
feat_meta("OPTION", "purge_available", "options.p1 [SHOP_PURGE]", "FLAG", None, "the purge is still on offer (schema 1.10)")
feat_meta("OPTION", "campfire", "options.content_id [CAMPFIRE]", "CAT", ("E_camp", 8), "1 Rest, 2 Smith, 3 Lift, 4 Toke, 5 Dig, 6 Recall")
feat_meta("OPTION", "amount", "options.p0 [CAMPFIRE, SINGING_BOWL]", "NUM", "Q", "Rest's heal; the Singing Bowl's max HP")
feat_meta("OPTION", "chest", "options.content_id [CHEST]", "CAT", ("E_chest", 8), "1 small, 2 medium, 3 large, 4 boss")
feat_meta("OPTION", "face_up", "options.p0 [MATCH_SLOT]", "FLAG", None, "the slot's card lies face up now")

# ---- MAPNODE (one token per map row with symbol != 0, at MAP decisions; "always" as the variant).
# A node is a source row (SOURCE_OF): a MAP option's action takes its node as its source.
feat_meta("MAPNODE", "symbol", "map.symbol", "CAT", ("E_room", 16), "the node's room; a row with symbol 0 has no node and no token (EMERALD, schema 1.16's burning elite, reads as ELITE under draft 10)")
feat_meta("MAPNODE", "x", "derived: row mod 7, + 1", "CAT", ("E_mapx", 8), "row 105 is the boss: x = -1, adds nothing")
feat_meta("MAPNODE", "y", "derived: row div 7, + 1", "CAT", ("E_mapy", 24), "row 105: y = 15")
feat_meta("MAPNODE", "edge_left", "map.edges bit 0", "FLAG", None, "an edge up to (x - 1, y + 1)")
feat_meta("MAPNODE", "edge_mid", "map.edges bit 1", "FLAG", None, "an edge up to (x, y + 1)")
feat_meta("MAPNODE", "edge_right", "map.edges bit 2", "FLAG", None, "an edge up to (x + 1, y + 1)")
feat_meta("MAPNODE", "visited", "map.dyn bit 0", "FLAG", None, "on the path taken")
feat_meta("MAPNODE", "current", "map.dyn bit 1", "FLAG", None, "the player's node")
feat_meta("MAPNODE", "reachable", "map.dyn bit 2", "FLAG", None, "a node the next map choice can reach")

# ---- ACTION: the out-of-combat verbs ----------------------------------------------------------
feat_meta("ACTION", "option content", "layout.src_row (options)", "ID", ("O(r)", 0), "CHOOSE_OPTION: the content of the option row (everything but enabled); its source: the option row, a MAP option's node under map_src = node")
feat_meta("ACTION", "price", "cards.price of the row", "NUM", "G", "SELECT_CARD on an OFFER_SHOP row: its price")

META_FEATURES = MF

# --------------------------------------------------------------------------------------------
# Draft 8: the run's history scalars (schema 1.11; notes/archive/m3.review.md items 25 and 27). Behind the
# encoding config's `history` switch, which needs `meta` (off: draft 7 to the row, so a draft-7
# checkpoint loads unchanged; `--init-grow 1` starts these tables at zero, so the grown model
# computes the checkpoint's function). Each value is a deterministic function of what the player
# saw (the `?` outcomes, the reward cards' rarities, the potion drops): public information the
# observation lacked before 1.11, and what the stage-3 search's determinizer already keeps.
# --------------------------------------------------------------------------------------------
HF = []


def feat_history(token, name, source, kind, arg, note=""):
    HF.append((token, name, source, kind, arg, note))


feat_history("GLOBAL", "event_monster", "derived: scalars.event_chance_monster div 10", "NUM", "V", "the ? room's monster chance in percent: 10 at an act's start, +10 per ? roll with another outcome, 10 again after a fight")
feat_history("GLOBAL", "event_shop", "derived: scalars.event_chance_shop div 10", "NUM", "V", "the shop chance in percent: 3, +3 per ? roll, 3 again after a shop")
feat_history("GLOBAL", "event_treasure", "derived: scalars.event_chance_treasure div 10", "NUM", "V", "the treasure chance in percent: 2, +2 per ? roll, 2 again after a chest")
feat_history("GLOBAL", "card_blizz", "scalars.card_blizz_randomizer", "NUM", "B", "the reward cards' rarity offset: 5 at the start and after a rare, -1 per common to -40")
feat_history("GLOBAL", "potion_mod", "scalars.blizzard_potion_mod", "NUM", "D", "the potion drop modifier: 0 at an act's start, -10 per drop, +10 per fight without one")

HISTORY_FEATURES = HF

# --------------------------------------------------------------------------------------------
# Draft 9: the later acts (M5, schema 1.13). Behind the encoding config's `acts` switch, on top of
# whichever lower layers are on (off: the previous draft to the row, so a draft-8 checkpoint loads
# unchanged; `--init-grow 1` starts this layer's own tables at zero, so the grown model computes
# the checkpoint's function on every observation without a held card, which is every observation
# before schema 1.13). GLOBAL reads the act, which schema 1.0 already wrote (constant in Act-1
# training, so unread until runs cross acts); POWER reads the card a power holds (StasisPower:
# the Bronze Orb's stolen card, which its tooltip names) in the card identity table the CARD
# tokens use, plus its upgrades. Both are direct column reads (no derived value), so the bridge's
# numpy port computes them from the exported slots as it does every other direct slot.
# --------------------------------------------------------------------------------------------
AF = []


def feat_acts(token, name, source, kind, arg, note=""):
    AF.append((token, name, source, kind, arg, note))


feat_acts("GLOBAL", "act", "scalars.act", "CAT", ("E_act", 8), "the act: 1-3 (4 behind the final-act flag); a run crosses them, and Acts 2-3 differ in monsters, events, the boss and the heal between acts")
feat_acts("POWER", "card", "powers.card_id", "ID", ("E_card", 512), "the card the power holds (StasisPower: the Bronze Orb's stolen card, returned to the hand at its death); the CARD tokens' identity table; 0 for every other power")
feat_acts("POWER", "card_upgrades", "powers.card_upgrades", "NUM", "C", "that card's upgrades")

ACTS_FEATURES = AF

# --------------------------------------------------------------------------------------------
# Draft 10: the final act (Act 4, schema 1.16). Behind the encoding config's `final` switch, on
# top of whichever lower layers are on (off: the previous draft to the row, so a draft-9
# checkpoint loads unchanged and a schema before 1.16 is read). Only flags, whose rows follow
# every other row of the row space; `--init-grow 1` starts them at zero. GLOBAL reads the top
# panel's key slots, PLAYER its facing while Surrounded (Act 4's Shield and Spear), a reward
# item its key link (a chest's RELIC item and its SAPPHIRE_KEY item: claiming one forgoes the
# other). The burning elite's node (room symbol EMERALD, never written before 1.16) reads under
# the switch as the ELITE symbol plus a `burning` flag, on its MAPNODE token and in a MAP option's
# O(r): the node is an elite, the emerald key's, with a buffed monster, so a grown checkpoint
# meets it as the elite it knows (`EMERALD_AS`). The OPTION and MAPNODE rows need the meta switch,
# whose tokens they are summands of (`inventory.features`).
# --------------------------------------------------------------------------------------------
FF = []


def feat_final(token, name, source, kind, arg, note=""):
    FF.append((token, name, source, kind, arg, note))


feat_final("GLOBAL", "final_act", "scalars.final_act", "FLAG", None, "the final act is available (Settings.isFinalActAvailable: the top panel's three key slots)")
feat_final("GLOBAL", "ruby_key", "scalars.ruby_key", "FLAG", None, "the ruby key is held (a campfire's Recall)")
feat_final("GLOBAL", "emerald_key", "scalars.emerald_key", "FLAG", None, "the emerald key is held (the burning elite's reward)")
feat_final("GLOBAL", "sapphire_key", "scalars.sapphire_key", "FLAG", None, "the sapphire key is held (a chest's, instead of its relic)")
feat_final("PLAYER", "facing_left", "scalars.facing_left", "FLAG", None, "while Surrounded (Act 4's Shield and Spear): the player faces left, so the monster on the right gets Back Attack; a targeted card or potion turns the player to its monster; 0 otherwise")
feat_final("MAPNODE", "burning", "derived: map.symbol = EMERALD", "FLAG", None, "the burning elite's node, which then reads as an ELITE symbol: the emerald key's elite, with a buffed monster")
feat_final("OPTION", "burning", "derived: options.p2 [MAP] = EMERALD", "FLAG", None, "a MAP option to the burning elite's node, whose map_symbol then reads ELITE")
feat_final("OPTION", "key_link", "options.p3 [REWARD]", "FLAG", None, "set when p3 is above 0 (the partner's row + 1): the item has a key-pair partner, and claiming one forgoes the other (a chest's RELIC and its SAPPHIRE_KEY)")

FINAL_FEATURES = FF
# Draft 10's reading of the burning elite's symbol: room symbol EMERALD reads as ELITE (on the
# MAPNODE token's symbol and a MAP option's map_symbol) plus the `burning` flag.
EMERALD_AS = ("EMERALD", "ELITE")
# Draft 10's direct option reads, per kind (as OPTION_CONTENT; a flag reads the column as v > 0).
FINAL_OPTION_CONTENT = {"REWARD": {"p3": "key_link"}}

# --------------------------------------------------------------------------------------------
# Draft 11: the map's paths (schema 1.19; docs/research/2026-10-11-map-paths-spec.md section 3).
# Behind the encoding config's `paths` switch, which needs `meta` and `final` (off: the previous
# draft to the row). The env's `paths` table describes a map node per row (row 0 the current one,
# row 1 + i the destination of options row i when it is a MAP option) and its `bags` table the
# public distributions of what the next MONSTER, ELITE and `?` room would bring. Draft 11 adds:
# - a token type ROOM, one token at every decision of an act or run episode (any `map` row with a
#   symbol), combat included: the current node's identity (its symbol in E_room, the burning
#   elite's EMERALD read as ELITE plus `burning` as draft 10 does; its row in E_mapy, the table a
#   MAP option's map_y = y + 1 reads), its path features P(r) (below), and the four bags, each a
#   learned d x d map of a probability-weighted sum of its ids' rows (kind BAG: sum_i p_i E[id_i]
#   with p = bags.p / 10000, in the table the id's coding names). With no current node (Neow, an
#   act's start before its first MAP choice) row 0 is zero: the identity and P(r) add nothing, the
#   bags still apply;
# - P(r), the path features (pseudo-token PATH, as C(r) is CONTENT's): what the paths from the node
#   to the boss hold, shared by the ROOM token (paths row 0) and a MAP option's CHOOSE_OPTION
#   (paths row 1 + its option row): the same tables, so the destination of a choice and the room
#   the player then stands on read alike. The action's O(r) already carries its destination's
#   symbol (map_symbol, E_room, with draft 10's reading) and row (map_y, E_mapy), so P(r) holds
#   only what O(r) lacks;
# - no MAPNODE tokens: a MAP option's CHOOSE_OPTION takes its option row as source (map_src =
#   option's reading); the `map` table stays in the observation, read only for the ROOM token's
#   presence.
# `--init-grow 1` from a draft-10 checkpoint starts P(r)'s tables, ROOM's `burning` flag and the
# four bag maps at zero (so every MAP action token is the checkpoint's) and ROOM's type row and
# mixer as MAPNODE's (the new token meets the trunk as a map node: its E_room and E_mapy rows are
# trained); the start cannot be the checkpoint's function (the MAPNODE tokens are gone and a new
# token sits in every act decision's attention).
# --------------------------------------------------------------------------------------------
PATHS_TOKEN_TYPES = ["ROOM"]
# The room types the end_<t> counts follow, in the spec's order (columns end_<t>_min, end_<t>_max).
PATH_TYPES = ("monster", "elite", "rest", "shop", "event")

PF = []


def feat_paths(token, name, source, kind, arg, note=""):
    PF.append((token, name, source, kind, arg, note))


# ---- ROOM (one token per act/run decision): the current node and the next rooms' bags -------
feat_paths("ROOM", "symbol", "derived: paths.symbol [row 0], EMERALD as ELITE", "CAT", ("E_room", 16), "the current node's room symbol (BOSS during the boss fight and until the next act); no row without a current node")
feat_paths("ROOM", "row", "paths.row [row 0]", "CAT", ("E_mapy", 24), "the node's row, 1-based (the boss node's 16 in every act, TheEnding included): y + 1, as a MAP option's map_y")
feat_paths("ROOM", "burning", "derived: paths.symbol [row 0] = EMERALD", "FLAG", None, "the player stands on the burning elite's node, whose symbol then reads ELITE")
feat_paths("ROOM", "path", "paths [row 0]", "ID", ("P(r)", 0), "the current node's path features P(r)")
feat_paths("ROOM", "next_monster", "bags.id, bags.p [bags.bag = 1, NEXT_MONSTER]", "BAG", ("E_encounter", 128), "the encounter the next MONSTER room (or a ? that rolls a fight) would start: sum p E_encounter[id] through its own d x d map; during a fight, the one after it")
feat_paths("ROOM", "next_elite", "bags.id, bags.p [bags.bag = 2, NEXT_ELITE]", "BAG", ("E_encounter", 128), "the next ELITE room's encounter (the burning elite's too), as next_monster")
feat_paths("ROOM", "qroll", "bags.id, bags.p [bags.bag = 3, QROLL]", "BAG", ("E_room", 16), "the next ? room's outcome (MONSTER, ELITE, SHOP, TREASURE, EVENT) in E_room")
feat_paths("ROOM", "event", "bags.id, bags.p [bags.bag = 4, EVENT]", "BAG", ("E_event", 128), "the event an EVENT outcome would start, in E_event")

# ---- P(r): the path features of a node (shared by ROOM and a MAP option's CHOOSE_OPTION) ----
feat_paths("PATH", "to_boss", "paths.to_boss", "NUM", "M", "edges from the node to the boss (0 at the boss)")
for _t in PATH_TYPES:
    for _m in ("min", "max"):
        feat_paths("PATH", f"end_{_t}_{_m}", f"paths.end_{_t}_{_m}", "NUM", "M", f"over every path to the boss, the {_m}imum count of {_t.upper()} nodes (the node itself included; ELITE counts EMERALD, EVENT every ?)")
for _t in ("monster", "elite"):
    for _m in ("min", "max"):
        feat_paths("PATH", f"rest_{_t}_{_m}", f"paths.rest_{_t}_{_m}", "NUM", "M", f"over every path to the first REST after the node, the {_m}imum count of {_t.upper()} nodes (the node included, the rest excluded)")
del _t, _m
feat_paths("PATH", "rest_none", "paths.rest_none", "FLAG", None, "no path reaches a REST after the node (row 14, the boss, Act 4 past its rest): the rest_ counts are 0")
feat_paths("PATH", "green_key", "paths.green_key", "CAT", ("E_greenkey", 4), "1 the burning elite reachable from the node (itself included), 2 not, 3 the emerald key held; 0 (no row) the final act off")

# ---- ACTION: a MAP option's destination ---------------------------------------------------
feat_paths("ACTION", "path content", "paths [row 1 + layout.src_row]", "ID", ("P(r)", 0), "CHOOSE_OPTION on a MAP option: its destination's P(r) (its symbol and row are O(r)'s map_symbol and map_y); its source is its option row")

PATHS_FEATURES = PF
# The bags, in `bags.bag`'s coding (1 + the index here): the ROOM feature that reads each and the
# vocabulary its ids index (spec section 2.2: bags 1-2 code `scalars.act_boss_id`'s encounters, 3
# the E_ROOM_SYMBOL codes, 4 `scalars.event_id`'s events).
ROOM_BAGS = tuple(name for token, name, _s, kind, _a, _n in PF if token == "ROOM" and kind == "BAG")
ROOM_BAG_TABLES = tuple(arg[0] for token, _name, _s, kind, arg, _n in PF if token == "ROOM" and kind == "BAG")

# Draft 11's Wing Boots columns (schema 1.20; the spec's 2.1b; no switch of their own: the encoding
# config's `wing`, resolved from the schema, `featurizer.EncodingConfig`). P(r) gains the flights to
# the burning elite's node (the minimum number of moves off the drawn edges, which Wing Boots'
# charges pay for), so the ROOM token and a MAP option's action read it; the action gains whether
# its move spends a charge. Their rows follow every other row of draft 11 (`inventory`), and
# `--init-grow 1` starts them at zero, so a schema-1.19 draft-11 checkpoint (ts_map's) keeps its
# function wherever `green_key` is unchanged (every state without Wing Boots).
WF = []


def feat_wing(token, name, source, kind, arg, note=""):
    WF.append((token, name, source, kind, arg, note))


feat_wing("PATH", "flights_to_burning", "derived: paths.flights_to_burning where paths.green_key is 1 or 2", "CAT", ("E_flights", 4), "the fewest flights (moves off the drawn edges) to the burning elite's node: row 0 = no row (no node, or green_key neither 1 nor 2: the key held, the final act off), row 1 = 0 flights (on a drawn path), row 2 = 1 flight, row 3 = unreachable (255: any other node of its row, or of a later row, or no burning elite; one flight lands on any node of the next row, so the env writes 0, 1 or 255 alone)")
feat_wing("ACTION", "needs_wing", "paths.needs_wing [row 1 + layout.src_row]", "FLAG", None, "CHOOSE_OPTION on a MAP option: the move spends a Wing Boots charge (its destination is off the drawn edges)")

WING_FEATURES = WF
# `flights_to_burning`'s reading: a count to FLIGHTS_MAX is its own row, above it (255: unreachable, or
# no burning elite) the last row. One flight reaches any node of the next row, so the env writes 0, 1
# or 255 alone (env/wing-boots' design note).
FLIGHTS_MAX = 1

# --------------------------------------------------------------------------------------------
# Draft 12: the draw odds and the next turn's sampled hands (schema 1.21; the user's design of
# 2026-10-14, notes/design.md "Draw-odds features"). Behind the encoding config's `draw` switch, on
# top of whichever lower layers are on (off: the previous draft to the row, so every checkpoint
# reads 1.21's observations unchanged; a schema before 1.21 is read). The network sees the draw
# pile as grouped CARD tokens with a count, but not the arithmetic over them (the map features'
# lesson: draft 11 put the paths' counting in the env). Two tables the env computes from the
# public state: `cards_draw`, on each draw-pile row the probability that a copy is among the next
# D, D + 3 and 2D cards drawn from the pile alone (D = `next_hand.next_draw`, `gameHandSize` as it
# stands at the decision: the next turn's draw); and `next_hand`, D
# and the min and max over ten sampled next-turn hands of the block and attack totals at card
# values and their best within `energy_master`. CARD gains the three odds in percent (class O: the
# fractions' knots on the integer percent, `cards_draw` / 100 rounded; 0 on every other row, no
# row), PLAYER the nine numbers (D a count, the totals quantities on the shared line). Number keys
# alone, after every other key; `--init-grow 1` starts them at zero, so the grown model computes
# the checkpoint's function until training moves them.
# --------------------------------------------------------------------------------------------
DRAW_TABLES = ("cards_draw", "next_hand")
# `cards_draw`'s unit (1/10000, as `bags.p`'s) and the percent the CARD slots read.
DRAW_UNIT = 10000
DRAW_PERCENT = 100

DF = []


def feat_draw(token, name, source, kind, arg, note=""):
    DF.append((token, name, source, kind, arg, note))


feat_draw("CARD", "p_draw_d", "derived: cards_draw.p_draw_d / 100, rounded", "NUM", "O", "a draw-pile row: the percent chance a copy is among the next D cards drawn from the draw pile alone (D = next_draw; 100 at a public position within it, 0 below it); 0 (no row) on every other row")
feat_draw("CARD", "p_draw_d3", "derived: cards_draw.p_draw_d3 / 100, rounded", "NUM", "O", "the same within the next D + 3 cards")
feat_draw("CARD", "p_draw_2d", "derived: cards_draw.p_draw_2d / 100, rounded", "NUM", "O", "the same within the next 2D cards (two turns' draws)")
feat_draw("PLAYER", "next_draw", "next_hand.next_draw", "NUM", "C", "D, gameHandSize as it stands at the decision: the next turn's draw (Draw Reduction lowers it, until the turn start that follows its removal's queuing)")
for _q, _what in (("block", "all the block (base block)"), ("attack", "all the attack (base damage x hits, X at energy_master)"),
                  ("block_e", "the best block within energy_master (a knapsack)"), ("attack_e", "the best attack within energy_master")):
    for _m in ("min", "max"):
        feat_draw("PLAYER", f"next_{_q}_{_m}", f"next_hand.next_{_q}_{_m}", "NUM", "Q",
                  f"over ten sampled next-turn hands (the turn ended now: retained cards, then D draws), the {_m}imum of {_what}")
del _q, _what, _m

DRAW_FEATURES = DF

# --------------------------------------------------------------------------------------------
# Draft 13: the thieves' escrow (schema 1.24, written with the env's `sts.gold_escrow`; reward fix
# II, docs/research/2026-10-19-persistent-charges-design.md "The observation"). Behind the encoding
# config's `gold` switch, on top of whichever lower layers are on (off: the previous draft to the
# row, so every checkpoint reads 1.24's observations unchanged; a schema before 1.24 is refused). A
# Looter's or Mugger's `stolenGold` is gold its death returns (the room's STOLEN_GOLD reward) and its
# escape takes for good; once the trainer charges the fight's permanent gold at the action (an
# escape's escrow, the room's forfeited gold), V needs to see what is at stake. MONSTER gains the two
# raw columns as gold amounts on the gold line (class G): the escrow, and the escrow again while the
# thief's next move is its escape. Number keys alone, direct column reads (the bridge's port reads
# exported slots), after every other key; `--init-grow 1` starts them at zero, so the grown model
# computes the checkpoint's function until training moves them. With the env flag off both columns
# are 0 (no row).
# --------------------------------------------------------------------------------------------
GOLD_COLUMNS = ("stolen_gold", "gold_at_risk")

GF = []


def feat_gold(token, name, source, kind, arg, note=""):
    GF.append((token, name, source, kind, arg, note))


feat_gold("MONSTER", "stolen_gold", "monsters.stolen_gold", "NUM", "G", "a Looter's or Mugger's escrow (stolenGold): the gold its hits took, returned as a STOLEN_GOLD reward if it dies, gone if it escapes; 0 (no row) for every other monster and with the env's gold_escrow off")
feat_gold("MONSTER", "gold_at_risk", "monsters.gold_at_risk", "NUM", "G", "the escrow again while the thief's next move is its escape (intent ESCAPE after its Smoke Bomb; shown under Runic Dome too: the executed SMOKE_BOMB fixes it); 0 (no row) otherwise")

GOLD_FEATURES = GF

# --------------------------------------------------------------------------------------------
# Draft 14: the S tokens (docs/research/2026-10-30-s-language/s-language.pdf, the build brief
# docs/research/2026-10-31-s-build-brief.md: section A is the contract this block mirrors). Behind the
# encoding config's `s` switch, on top of `paths` (the S type's code follows ROOM's, so the type codes
# stay contiguous; off: the previous draft to the row). An S token is one row of the `preview` array
# (`int16 [B, P, PCOLS]`, P at most `PREVIEW_P_MAX`, a padding row `action` -1): what the engine
# computed about one legal action by playing it on K_S determinized copies (the preview), diffed
# against the root: a kind (`S_KINDS`), a subject (`S_SUBJ`: a creature, a card row, a card id, a
# pile, a relic row, a potion slot, a class of cards), the kind's own slots, and the `varies`
# qualifier (min, max, share) where the copies disagreed. The array is trainer-side (the search pool's
# first ply, `sts_train.preview`), not an observation table; the Rust side (`crates/sts-env/src/preview.rs`)
# owns the enum and the columns and will export them as `sts_env.PREVIEW`, which this block must then
# equal (a test to add with it); until then the names below are the contract's.
#
# The reading of each column is per kind (`S_READ`): a number goes to the number key of its class
# (HP, block and damage on the quantity line Q, counts C, gold G, a relic counter R, a power amount S
# signed), an id to the entity table it names (E_card, E_power, E_potion, E_relic, E_loc, E_intent), the
# small enumerations to tables of their own (E_saux, E_ssub, E_sext: one table per column across the
# kinds, the kind row telling them apart). `min` and `max` follow `new`'s class (an event kind's: `n`'s)
# and are read on `varies` tokens alone, as is `share` (the writer's rounded percent, read as is on class O:
# an integer, so the S bags stay integers and deduplicate, draft 12's reason). The flags are flag rows.
# The ACTION token gains one flag, `s_overflow`: its preview dropped tokens to the budget. Engine
# vocabulary ids in the array are 0-based (the amendments' A'.1; the SELECT `ext` sentinels -1 and -2); the
# tables are indexed at id + 1 as the observation's id columns are. Every pile is the schema's `loc` code
# (A'.6). The readings below follow the amendments A' and track 1's writer as built (`crates/sts-env/src/preview.rs`,
# `sts_env.PREVIEW["notes"]`): RANDOM_COST's scope in `aux`, ADDED's destination pile in `aux`, MOVED's draw spot in
# `sub` (its `aux` 0, loc NONE, a card that is gone), RELIC's `used_up + 2 grayscale` in `sub` and `aux0` in `ext`, a
# flag power's amount -1 as the table shows it.
# --------------------------------------------------------------------------------------------
S_TOKEN_TYPES = ["S"]
# The contract's array: 40 actions x 16 tokens, 14 columns, in this order.
PREVIEW_P_MAX = 640
PREVIEW_COLS = ("action", "kind", "subj_type", "subj", "aux", "new", "delta", "n", "sub", "ext", "min", "max", "share", "flags")
PREVIEW_PCOLS = len(PREVIEW_COLS)
# The 33 kinds, in the contract's order (the enum's codes).
S_KINDS = ["WIN", "LOSE", "ESCAPED", "SAVED", "MONSTER_GONE", "HP", "BLOCK", "POWER", "INTENT", "INCOMING_NET", "ENERGY", "MAX_HP",
           "GOLD", "POTION", "RELIC", "PLAYS_LEFT", "MOVED", "ADDED", "UPGRADED", "COST", "VALUE", "PLAYABLE", "DRAW", "SHUFFLE",
           "RANDOM_ADDED", "RANDOM_DISCARD", "RANDOM_EXHAUST", "RANDOM_HITS", "PLAYED", "RANDOM_COST", "SELECT", "TURN_ENDS",
           "END_TURN"]
# `subj_type`: what `subj` names.
S_SUBJ = ["NONE", "CREATURE", "CARD_ROW", "CARD_ID", "PILE", "RELIC_ROW", "POTION_SLOT", "CLASS"]
# `flags`' bits (the writer's FLAG_NAMES, in bit order).
S_FLAG_BITS = ("varies", "overflow", "end_turn", "turn_ends", "skippable")
# The writer's budget per action (its S_MAX; the featurizer takes any count).
S_MAX = 16
# Per kind, how each of the columns new, delta, n, sub, aux and ext is read: a knot class (a number key
# `s.<column>_<class>`; delta signed, and class S signed on every column), a table name (an id, indexed
# at the value + 1 for the engine vocabularies: E_card, E_power, E_potion; a schema enum code as it
# stands: E_loc, E_intent), or "cat" (the column's own table: E_saux, E_ssub, E_sext). A column not
# named reads nothing for that kind. `min` and `max` read as `new` where it is a number, else as `n`.
S_READ = {
    "WIN": {"new": "Q", "n": "Q", "sub": "G"},  # hp, max_hp, gold after the post-combat effects
    "LOSE": {},
    "ESCAPED": {},
    "SAVED": {"aux": "cat"},  # by: Lizard Tail, Fairy in a Bottle
    "MONSTER_GONE": {"aux": "cat"},  # how: dies, half-dead, escapes, minion
    "HP": {"new": "Q", "delta": "Q", "n": "C", "sub": "cat"},  # hits; type normal, thorns, hp_loss, heal
    "BLOCK": {"new": "Q", "delta": "Q"},
    "POWER": {"aux": "E_power", "new": "S", "delta": "S"},  # the power; its amount after (signed)
    "INTENT": {"new": "Q", "delta": "Q", "n": "C", "sub": "E_intent"},  # per-hit damage, hits, the intent kind
    "INCOMING_NET": {"new": "Q", "delta": "Q"},
    "ENERGY": {"new": "C", "delta": "C"},
    "MAX_HP": {"new": "Q", "delta": "Q"},
    "GOLD": {"new": "G", "delta": "G"},
    "POTION": {"new": "E_potion"},  # the slot's potion after (-1 empty: no row)
    "RELIC": {"new": "R", "delta": "S", "sub": "cat", "ext": "cat"},  # the counter after; used_up + 2 grayscale; aux0
    "PLAYS_LEFT": {"new": "C", "delta": "C"},
    "MOVED": {"aux": "E_loc", "sub": "cat", "n": "C"},  # the destination pile (NONE: gone); the draw-pile spot (NA elsewhere); the cards moved
    "ADDED": {"aux": "E_loc", "n": "C", "sub": "cat", "ext": "cat"},  # the destination pile; count; spot; attrs bits
    "UPGRADED": {"n": "C"},  # the level
    "COST": {"new": "C", "delta": "C", "sub": "cat"},  # scope: turn, combat, next play
    "VALUE": {"new": "Q", "delta": "Q", "aux": "cat", "ext": "cat"},  # field dmg/block/magic; the target row (-1 any)
    "PLAYABLE": {"new": "C", "delta": "C"},  # 0/1 after; the delta tells the flip's direction
    "DRAW": {"n": "C", "aux": "cat"},  # the count; the class
    "SHUFFLE": {"aux": "cat"},  # refill, full
    "RANDOM_ADDED": {"n": "C", "aux": "cat", "sub": "cat", "ext": "cat"},  # count; the class; spot; attrs (the pile: subj, a PILE)
    "RANDOM_DISCARD": {"n": "C"},
    "RANDOM_EXHAUST": {"n": "C"},
    "RANDOM_HITS": {"n": "C", "sub": "Q"},  # hits; the per-hit damage
    "PLAYED": {"n": "C", "aux": "cat", "ext": "cat"},  # count; source copy/unknown; fizzled
    "RANDOM_COST": {"aux": "cat", "n": "C", "sub": "cat", "ext": "cat"},  # the scope; count; lo; hi
    "SELECT": {"aux": "cat", "n": "C", "sub": "C", "ext": "E_card"},  # purpose; n_min; n_max; the assumed pick (-1 skip: a flag)
    "TURN_ENDS": {},
    "END_TURN": {},
}
# The small enumerations' tables (`"cat"` above), one per column; index 0 is a real value in the first two
# (`inventory.FULL_TABLES`), `ext` is read as the value + 2 (-2 none, -1 skip or any).
S_CAT_TABLE = {"aux": ("E_saux", 16), "sub": ("E_ssub", 16), "ext": ("E_sext", 16)}
# The number classes each column takes, in the keys' order (a signed class gets its negative table too).
S_NUM_CLASSES = {"new": ("Q", "C", "G", "R", "S"), "delta": ("Q", "C", "G", "S"), "n": ("C", "Q"), "sub": ("Q", "C", "G"),
                 "min": ("Q", "C", "G", "R", "S"), "max": ("Q", "C", "G", "R", "S")}
S_SIGNED = {"delta": ("Q", "C", "G", "S"), "new": ("S",), "min": ("S",), "max": ("S",), "n": (), "sub": ()}

SF = []


def feat_s(token, name, source, kind, arg, note=""):
    SF.append((token, name, source, kind, arg, note))


feat_s("S", "kind", "preview.kind", "CAT", ("E_skind", len(S_KINDS)), "the token's kind (S_KINDS); every row of the table is learned")
feat_s("S", "subj_type", "preview.subj_type", "CAT", ("E_ssubj", len(S_SUBJ)), "what the subject is (S_SUBJ); 0 none")
feat_s("S", "subj_card", "derived: preview.subj [subj_type CARD_ROW: cards.card_id of the row; CARD_ID: the id + 1]", "ID", ("E_card", 512),
       "the subject card's identity, in the CARD tokens' table; a card row's token also carries the row's src id")
feat_s("S", "subj_relic", "derived: relics.relic_id [subj_type RELIC_ROW]", "ID", ("E_relic", 256), "the subject relic")
feat_s("S", "subj_pile", "derived: preview.subj [subj_type PILE]", "CAT", ("E_loc", 16), "the subject pile, in the schema's loc enum")
feat_s("S", "subj_class", "derived: preview.subj + 1 [subj_type CLASS]", "CAT", ("E_sclass", 5), "every skill, every attack, every hand card, every card")
feat_s("S", "aux_power", "derived: preview.aux + 1 [POWER]", "ID", ("E_power", 256), "the power a POWER token is about")
feat_s("S", "aux_pile", "derived: preview.aux [MOVED, ADDED]", "CAT", ("E_loc", 16), "a MOVED or ADDED token's destination pile (the schema's loc code; MOVED's NONE: the card is gone, a played power consumed)")
feat_s("S", "aux", "derived: preview.aux [the kinds S_READ reads as cat]", "CAT", S_CAT_TABLE["aux"], "the kind's own small enumeration (SAVED's by, MONSTER_GONE's how, VALUE's field, SELECT's purpose, PLAYED's source, DRAW's and RANDOM_ADDED's class, SHUFFLE's kind, RANDOM_COST's scope); every row learned")
feat_s("S", "sub_intent", "derived: preview.sub [INTENT]", "CAT", ("E_intent", 24), "an INTENT token's intent kind after, the MONSTER token's enum")
feat_s("S", "sub", "derived: preview.sub [the kinds S_READ reads as cat]", "CAT", S_CAT_TABLE["sub"], "HP's type, COST's scope, ADDED's, RANDOM_ADDED's and MOVED's spot in the draw pile (NA elsewhere), RANDOM_COST's lo, RELIC's used_up + 2 grayscale; every row learned")
feat_s("S", "ext", "derived: preview.ext + 2 [the kinds S_READ reads as cat]", "CAT", S_CAT_TABLE["ext"], "ADDED's and RANDOM_ADDED's attrs bits, PLAYED's fizzled, VALUE's target row (-1 any), RANDOM_COST's hi, RELIC's aux0; -2 none")
feat_s("S", "ext_card", "derived: preview.ext + 1 [SELECT, ext >= 0]", "ID", ("E_card", 512), "the pick the preview assumed at the selection screen")
feat_s("S", "new_potion", "derived: preview.new + 1 [POTION, new >= 0]", "ID", ("E_potion", 64), "the slot's potion after")
for _col, _classes in S_NUM_CLASSES.items():
    for _cls in _classes:
        feat_s("S", f"{_col}_{_cls.lower()}", f"derived: preview.{_col} [the kinds S_READ reads on class {_cls}]",
               "NUM±" if _cls in S_SIGNED[_col] else "NUM", _cls,
               {"new": "the value after", "delta": "after minus before", "n": "hits or a count (WIN: max_hp)",
                "sub": "RANDOM_HITS' per-hit damage, SELECT's n_max, WIN's gold", "min": "varies: the minimum over the copies",
                "max": "varies: the maximum over the copies"}[_col])
del _col, _classes, _cls
feat_s("S", "share", "derived: preview.share [varies]", "NUM", "O", "the percent of the copies in which the entry exists (the writer's rounded percent, 0-100); stated tokens add no row")
for _bit in S_FLAG_BITS:
    feat_s("S", _bit, f"derived: preview.flags bit {S_FLAG_BITS.index(_bit)}", "FLAG", None,
           {"varies": "the copies disagreed: min, max and share are read", "overflow": "the action's first token: tokens were dropped to the budget",
            "end_turn": "an END TURN preview (read at the next turn's start, through the monsters' turn)",
            "turn_ends": "the action ends the turn (Time Eater's Time Warp)", "skippable": "the selection screen could be skipped"}[_bit])
del _bit
feat_s("S", "pick_skip", "derived: preview.ext = -1 [SELECT]", "FLAG", None, "the preview assumed the skip at the selection screen")
feat_s("ACTION", "s_overflow", "derived: any preview row of the action with flags bit 1", "FLAG", None, "the action's preview dropped tokens to the budget of 16 (the budget's overflow flag on the action token)")

S_FEATURES = SF

# --------------------------------------------------------------------------------------------
# Draft 15: the map's route and the root (schema 1.26; docs/research/2026-11-11-map-route-spec.md
# section 3, the user's decisions in its section 0). Behind the encoding config's `route` switch, on
# top of `paths` (off: the previous draft to the row, and the root read as no node: the guard below).
# Schema 1.26 widens `paths` to 48 columns: 26 more counts per node (when rooms come, not only how
# many there are to the boss, and what one path can hold together), every count over the paths Wing
# Boots' charges allow, and it writes a virtual node in row 0 before an act's first map click, the
# root (`exists` 1, `symbol` 0, `row` 0: a node below the act's first row joined to every starting
# node; Neow's decisions and every act's first map screen), where the schemas before wrote zeros.
# Draft 15 adds:
# - P(r) gains the 26 columns as number keys of class M (the map's distances and counts, every
#   integer 0..16; "none" is written 0 and adds no row), direct column reads in the table's order,
#   after every other slot of P(r) (Wing Boots' flights included), so wherever P(r) is read: the ROOM
#   token (paths row 0) and a MAP option's CHOOSE_OPTION (paths row 1 + its option row);
# - the root: with the switch on, row 0 at the root is read as a node's row (its symbol 0 and row 0
#   add no row of E_room or E_mapy), and P(root), every slot of it, old and new, reaches the ROOM
#   token through a learned bias-free d x d map of its own (kind ROOT below, `room_root`: the bags'
#   idiom), not as the token's own summands; at a real node P(r) enters as it always did.
# With the switch off every reader zeroes a row 0 whose `row` is 0 (`Featurizer._node_row`, the
# guard: the env always writes the root, and a network without draft 15 reads Neow and an act's
# start as it was trained). Number keys alone and one map: `--init-grow 1` starts the 26 tables and
# the map at zero, so the grown model computes the checkpoint's function on every observation of
# schema 1.26 (the keys are summands of tokens the checkpoint has; the root's ROOM token is then
# the checkpoint's "no current node").
# --------------------------------------------------------------------------------------------
# The types of the `next_<t>_min` and `next_<t>_max` columns, in the table's order (columns 22-25, 26-28).
ROUTE_NEXT_MIN = ("shop", "rest", "elite", "event")
ROUTE_NEXT_MAX = ("elite", "rest", "shop")

RF = []


def feat_route(token, name, source, kind, arg, note=""):
    RF.append((token, name, source, kind, arg, note))


# ---- P(r): the 26 route columns (schema 1.26's columns 22-47, in the table's order) ---------
for _t in ROUTE_NEXT_MIN:
    feat_route("PATH", f"next_{_t}_min", f"paths.next_{_t}_min", "NUM", "M", f"the fewest moves from the node to the first {_t.upper()} node after it (1: a successor is one); 0 (no row): no path meets one")
for _t in ROUTE_NEXT_MAX:
    feat_route("PATH", f"next_{_t}_max", f"paths.next_{_t}_max", "NUM", "M", f"when every path from the node meets {_t.upper()} nodes after it: the most moves any path takes to its first one (unavoidable within that many moves); 0 (no row): some path meets none")
for _m in ("min", "max"):
    feat_route("PATH", f"shop_fights_{_m}", f"paths.shop_fights_{_m}", "NUM", "M", f"over the paths that meet a SHOP after the node, the {_m}imum count of fights (MONSTER and ELITE nodes, the node included) on the path to its first shop; 0 also when no shop is ahead (next_shop_min 0)")
for _m in ("min", "max"):
    feat_route("PATH", f"campfire_fights_{_m}", f"paths.campfire_fights_{_m}", "NUM", "M", f"over the paths that meet a REST after the node, the {_m}imum count of fights (MONSTER and ELITE nodes summed on one path, the node included) on the path to its first rest; 0 also when no rest is ahead (rest_none)")
for _w, _rows in (("early", "rows 1-8, before the treasure row"), ("late", "rows 10-15, after the treasure row (TheEnding: every row)")):
    for _t in ("elite", "rest"):
        for _m in ("min", "max"):
            feat_route("PATH", f"{_w}_{_t}_{_m}", f"paths.{_w}_{_t}_{_m}", "NUM", "M", f"over every path, the {_m}imum count of its {_t.upper()} nodes in {_rows}, the node included")
for _k in (1, 2, 3):
    feat_route("PATH", f"elite{_k}_rest_max", f"paths.elite{_k}_rest_max", "NUM", "M", f"over the paths with at least {_k} ELITE node{'s' if _k > 1 else ''} (the node included), the most REST nodes on one; 0 also when there is no such path (end_elite_max below {_k})")
for _k in (1, 2, 3):
    feat_route("PATH", f"elite{_k}_monster_min", f"paths.elite{_k}_monster_min", "NUM", "M", f"over the same paths (at least {_k} ELITE node{'s' if _k > 1 else ''}), the fewest MONSTER nodes on one; 0 also when there is no such path")
feat_route("PATH", "rested_elite_max", "paths.rested_elite_max", "NUM", "M", "over every path, the most ELITE nodes on it whose predecessor on the path is a REST (an elite at the node itself never counts)")
del _t, _m, _w, _rows, _k

# ---- ROOM: the root ---------------------------------------------------------------------------
feat_route("ROOM", "root", "paths [row 0] where paths.exists = 1 and paths.row = 0", "ROOT", ("P(r)", 0), "before the act's first map click (Neow's decisions, the act's first map screen): P(root), every slot of it, through the learned bias-free d x d map room_root; the token then has no P(r) summand of its own, no symbol and no row")

ROUTE_FEATURES = RF
# The 26 columns, in the table's order (the featurizer's direct reads, `Featurizer._path`).
ROUTE_COLUMNS = tuple(name for token, name, *_ in RF if token == "PATH")

# How an OPTION's content columns are read per `options.kind` (the table the features above
# spell out), kind -> {column: feature name}: the featurizer and the document both read it.
OPTION_CONTENT = {
    "MAP": {"p0": "map_x", "p1": "map_y", "p2": "map_symbol"},
    "EVENT": {"content_id": "event", "p0": "ev_label", "p1": "ev_p1", "p2": "ev_p2", "p3": "ev_p3", "p6": "card_upgrades"},
    "NEOW": {"content_id": "neow", "p0": "neow_drawback", "p2": "neow_cost", "p3": "neow_amount"},
    "REWARD": {"content_id": "reward_type", "p0": "gold", "p1": "relic", "p2": "potion"},
    "SHOP_RELIC": {"content_id": "relic", "p0": "price"},
    "SHOP_POTION": {"content_id": "potion", "p0": "price"},
    "SHOP_PURGE": {"p0": "price", "p1": "purge_available"},
    "CAMPFIRE": {"content_id": "campfire", "p0": "amount"},
    "BOSS_RELIC": {"content_id": "relic"},
    "CHEST": {"content_id": "chest"},
    "SINGING_BOWL": {"p0": "amount"},
    "MATCH_SLOT": {"content_id": "card", "p0": "face_up", "p1": "card_upgrades"},
    "SHOP": {"p0": "price"},
}

# The entity an EVENT row names (schema 1.10: We Meet Again's potion and card, Dead Adventurer's
# elite): its kind is in OPTION_ENTITY_COLS[0] (the schema's `option_entity` enum) and its id + 1 in
# OPTION_ENTITY_COLS[1], read into the feature of that kind (a card's upgrades, `p6`, are in
# OPTION_CONTENT). The featurizer, the reference and the document all read these three names.
OPTION_ENTITY_KIND = "EVENT"
OPTION_ENTITY_COLS = ("p4", "p5")
OPTION_ENTITY = {"CARD": "card", "POTION": "potion", "RELIC": "relic", "ENCOUNTER": "encounter"}

# The small enumerations draft 7 introduces (code = ordinal + 1, 0 = none), for the document.
OPTION_ENUMS = {
    "E_rewtype": ["CARD", "GOLD", "RELIC", "POTION", "STOLEN_GOLD", "EMERALD_KEY", "SAPPHIRE_KEY"],
    "E_camp": ["REST", "SMITH", "LIFT", "TOKE", "DIG", "RECALL"],
    "E_chest": ["SMALL", "MEDIUM", "LARGE", "BOSS"],
}

# Columns the meta switch leaves unread, with the reason (the baseline's list is NOT_ENCODED).
META_NOT_ENCODED = {
    "scalars.schema_version": "a constant of the interface",
    "scalars.event_chance_monster": "draft 8: GLOBAL under the history switch",
    "scalars.event_chance_shop": "draft 8: GLOBAL under the history switch",
    "scalars.event_chance_treasure": "draft 8: GLOBAL under the history switch",
    "scalars.card_blizz_randomizer": "draft 8: GLOBAL under the history switch",
    "scalars.blizzard_potion_mod": "draft 8: GLOBAL under the history switch",
    "scalars.act": "constant in Act-1 training; draft 9: GLOBAL under the acts switch",
    "powers.card_id": "schema 1.13; draft 9: POWER under the acts switch",
    "powers.card_upgrades": "schema 1.13; draft 9: POWER under the acts switch",
    "scalars.final_act": "schema 1.16; draft 10: GLOBAL under the final switch",
    "scalars.ruby_key": "schema 1.16; draft 10: GLOBAL under the final switch",
    "scalars.emerald_key": "schema 1.16; draft 10: GLOBAL under the final switch",
    "scalars.sapphire_key": "schema 1.16; draft 10: GLOBAL under the final switch",
    "scalars.facing_left": "schema 1.16; draft 10: PLAYER under the final switch",
    "scalars.free_kill_plays_0": "schema 1.17: free-kill export, not an input",
    "scalars.free_kill_plays_1": "schema 1.17: free-kill export, not an input",
    "scalars.free_kill_plays_2": "schema 1.17: free-kill export, not an input",
    "scalars.free_kill_flags": "schema 1.17: free-kill export, not an input",
    "scalars.free_kill_exempt_0": "schema 1.18: free-kill export, not an input",
    "scalars.free_kill_exempt_1": "schema 1.18: free-kill export, not an input",
    "scalars.free_kill_exempt_2": "schema 1.18: free-kill export, not an input",
    "paths.*": "schema 1.19 (Wing Boots' two columns at 1.20; the 26 route columns and the root at 1.26); drafts 11 and 15: the ROOM token and MAP options' CHOOSE_OPTION under the paths switch, the route columns and the root under route",
    "bags.*": "schema 1.19; draft 11: the ROOM token under the paths switch",
    "cards_draw.*": "schema 1.21; draft 12: CARD under the draw switch",
    "next_hand.*": "schema 1.21; draft 12: PLAYER under the draw switch",
    "act_deck.*": "schema 1.22: what each legal SELECT_CARD/CHOOSE_OPTION does to the deck, relics and max HP (the option cross-attention's input, not encoded yet)",
    "monsters.stolen_gold": "schema 1.24 (the env's gold_escrow): a thief's escrow; draft 13: MONSTER under the gold switch",
    "monsters.gold_at_risk": "schema 1.24 (the env's gold_escrow): the escrow while the thief's escape is next; draft 13: MONSTER under the gold switch",
    "counts.*": "schema 1.23: the row's derived token counts and bounds (the host's pass sizes), never a feature",
    "hashes.*": "schema 1.23: the row's per-table hashes (the host's row keys), never a feature",
    "cards.misc": "Ritual Dagger's grown damage, which its base_damage already shows (the kill sets the master card's baseDamage from misc, and the combat copy starts from it)",
    "hand_dmg.tgt0..tgt5": "read by the ACTION tokens (hover_dmg), row h and column t",
    "mask": "decides which ACTION tokens exist; never a feature",
    "options.ref_row": "a MAP option's map row: no summand; it names the node whose MAPNODE token the option's action takes as its source (map_src = node)",
    "potions.slot_exists": "decides which POTION tokens exist",
}

# --------------------------------------------------------------------------------------------
# Relations (spec §2.5): the creature a token belongs to. Attention adds a learned per-head
# bias between two tokens of the same creature, and between an action and its source row.
# The ids: 0 none, 1 the player, 2 + m monster row m. Draft 7 adds one owner out of combat, a
# reward item: item k of a reward screen's list is ``ITEM_CREATURE_BASE + k`` (after the six
# monster rows; gen_tables checks it), carried by its REWARD option row (``opt k`` is item k), the
# CHOOSE_OPTION that takes it and the OFFER_REWARD card rows whose ``cards.group`` is k (review
# finding N2: with Prayer Wheel's two card items the two options have the same content and differ
# only by the cards they are related to). No monster, power or targeted action is written out of
# combat, so beta_same serves the creatures in a fight and the reward items between fights.
# --------------------------------------------------------------------------------------------
ITEM_CREATURE_BASE = 8
CREATURE_OF = {
    "PLAYER": "the player",
    "MONSTER": "monster row m",
    "POWER": "its owner (powers.owner): the player or monster row m",
    "ORB (draft 16)": "the player",
    "ACTION": "its target (layout.tgt_row): monster row t; none for an untargeted action",
    "CARD (draft 7)": f"an OFFER_REWARD row whose group k is 0 or more: reward item k ({ITEM_CREATURE_BASE} + k); none otherwise",
    "OPTION (draft 7)": f"a REWARD row r: reward item r ({ITEM_CREATURE_BASE} + r); none otherwise",
    "ACTION: CHOOSE_OPTION (draft 7)": f"on a REWARD row r: reward item r ({ITEM_CREATURE_BASE} + r); none otherwise",
    "GLOBAL, VALUE, RELIC, POTION, MAPNODE, ROOM (draft 11)": "none",
}

# Sources (spec §2.5): a source row carries the id ``SOURCE_BASE[table] + row`` and every action
# that uses it carries the same id, so beta_src relates the two. The bases follow each other with
# room for every row of the schema's table (gen_tables checks it); 0 is none. Draft 7 adds the
# option rows and the map nodes. The ``map_src`` switch of the encoding config says what a MAP
# option's CHOOSE_OPTION takes as its source: its node's MAPNODE token (``node``, the default:
# notes/archive/m3.review.md item 13; the options row's ``ref_row`` names the node), or its option row as
# every other kind does (``option``, the ablation: then no MAPNODE token carries a source).
SOURCE_BASE = {"cards": 1, "potions": 97, "options": 102, "map": 134}
MAP_SRC = ("node", "option")
_B = SOURCE_BASE
SOURCE_OF = {
    "CARD": f"its row r: {_B['cards']} + r",
    "POTION": f"its slot s: {_B['potions']} + s",
    "OPTION (draft 7)": f"its row r: {_B['options']} + r",
    "MAPNODE (draft 7)": f"its map row j: {_B['map']} + j (map_src = node); none with map_src = option",
    "ACTION: PLAY, SELECT_CARD": "the card row's",
    "ACTION: USE_POTION, DISCARD_POTION": "the potion slot's",
    "ACTION: CHOOSE_OPTION (draft 7)": f"the option row's; a MAP option's its node's, {_B['map']} + ref_row (map_src = node; draft 11 has no MAPNODE token: the option row's)",
    "every other token": "none",
}
del _B

# Observation columns no feature of the combat encoding reads, with the reason ("draft 7" marks
# the ones the meta switch encodes).
NOT_ENCODED = {
    "scalars.schema_version": "a constant of the interface",
    "scalars.act": "constant in Act-1 training; draft 9: GLOBAL under the acts switch",
    "scalars.floor": "no effect inside a combat; draft 7: GLOBAL",
    "scalars.gold": "no effect on combat play; draft 7: GLOBAL",
    "scalars.deck_size": "the master deck is not a combat pile; draft 7: GLOBAL",
    "scalars.act_boss_id": "draft 7: GLOBAL",
    "scalars.event_id": "draft 7: GLOBAL",
    "scalars.event_screen": "draft 7: GLOBAL",
    "scalars.purge_cost": "draft 7: GLOBAL",
    "scalars.event_chance_monster": "the run's history, no effect on combat play; draft 8: GLOBAL",
    "scalars.event_chance_shop": "the run's history; draft 8: GLOBAL",
    "scalars.event_chance_treasure": "the run's history; draft 8: GLOBAL",
    "scalars.card_blizz_randomizer": "the run's history; draft 8: GLOBAL",
    "scalars.blizzard_potion_mod": "the run's history; draft 8: GLOBAL",
    "cards.misc": "Ritual Dagger's grown damage, which its base_damage already shows (the kill sets the master card's baseDamage from misc, and the combat copy starts from it)",
    "powers.card_id": "schema 1.13 (the card a power holds); draft 9: POWER under the acts switch",
    "powers.card_upgrades": "schema 1.13; draft 9: POWER under the acts switch",
    "scalars.final_act": "schema 1.16 (the final act's key slots); draft 10: GLOBAL under the final switch",
    "scalars.ruby_key": "schema 1.16; draft 10: GLOBAL under the final switch",
    "scalars.emerald_key": "schema 1.16; draft 10: GLOBAL under the final switch",
    "scalars.sapphire_key": "schema 1.16; draft 10: GLOBAL under the final switch",
    "scalars.facing_left": "schema 1.16 (Act 4's Back Attack side); draft 10: PLAYER under the final switch",
    "scalars.free_kill_plays_0": "schema 1.17: free-kill export, not an input",
    "scalars.free_kill_plays_1": "schema 1.17: free-kill export, not an input",
    "scalars.free_kill_plays_2": "schema 1.17: free-kill export, not an input",
    "scalars.free_kill_flags": "schema 1.17: free-kill export, not an input",
    "scalars.free_kill_exempt_0": "schema 1.18: free-kill export, not an input",
    "scalars.free_kill_exempt_1": "schema 1.18: free-kill export, not an input",
    "scalars.free_kill_exempt_2": "schema 1.18: free-kill export, not an input",
    "cards.price": "shop only; draft 7: CARD and SELECT_CARD on OFFER_SHOP rows",
    "cards_b.bottled": "out of combat only; draft 7: CARD",
    "hand_dmg.tgt0..tgt5": "read by the ACTION tokens (hover_dmg), row h and column t",
    "mask": "decides which ACTION tokens exist; never a feature",
    "options.*": "out-of-combat decisions; draft 7: OPTION tokens and CHOOSE_OPTION actions",
    "map.*": "out-of-combat decisions; draft 7: MAPNODE tokens",
    "paths.*": "schema 1.19 (Wing Boots' two columns at 1.20; the 26 route columns and the root at 1.26); drafts 11 and 15: the ROOM token and MAP options' CHOOSE_OPTION under the paths switch, the route columns and the root under route",
    "bags.*": "schema 1.19; draft 11: the ROOM token under the paths switch",
    "cards_draw.*": "schema 1.21; draft 12: CARD under the draw switch",
    "next_hand.*": "schema 1.21; draft 12: PLAYER under the draw switch",
    "act_deck.*": "schema 1.22: what each legal SELECT_CARD/CHOOSE_OPTION does to the deck, relics and max HP (the option cross-attention's input, not encoded yet)",
    "monsters.stolen_gold": "schema 1.24 (the env's gold_escrow): a thief's escrow; draft 13: MONSTER under the gold switch",
    "monsters.gold_at_risk": "schema 1.24 (the env's gold_escrow): the escrow while the thief's escape is next; draft 13: MONSTER under the gold switch",
    "counts.*": "schema 1.23: the row's derived token counts and bounds (the host's pass sizes), never a feature",
    "hashes.*": "schema 1.23: the row's per-table hashes (the host's row keys), never a feature",
    "potions.slot_exists": "decides which POTION tokens exist",
}
# cards.pos is encoded only on pos_known rows; hand index, pick order and choice index are not.

# --------------------------------------------------------------------------------------------
# Typed card effects (spec §4). Numeric keys, each with its own number table; flags.
# A value is "D" (the damage column), "B" (the block column), "M" (the magic column), an int
# constant, or (base, upgraded) constants.
# --------------------------------------------------------------------------------------------
EFFECT_KEYS = {
    "dmg": ("Q", "damage per hit"),
    "hits": ("C", "number of hits"),
    "block": ("Q", "block gained"),
    "vuln": ("S", "Vulnerable applied to enemies"),
    "weak": ("S", "Weak applied to enemies"),
    "str": ("S", "Strength the player gains"),
    "enemy_str": ("S", "Strength an enemy loses"),
    "draw": ("C", "cards drawn"),
    "energy": ("C", "energy gained"),
    "hp_loss": ("Q", "HP the player loses (on play, or at end of turn in hand)"),
    "heal": ("Q", "HP the player heals"),
    "exh": ("C", "other cards exhausted"),
    "status": ("C", "status cards added to the player's piles"),
    "gen": ("C", "other cards created, copied or fetched"),
    "magic": ("S", "the card's raw magic number, whatever it means"),
    # Draft 16 (the switch; docs/research/2026-11-22-multichar/effects, decided by the user 2026-11-22): twelve keys for
    # the other characters' cards, after today's (the old keys keep their columns in the featurizer's card table).
    "channel": ("C", "orbs channelled"),
    "poison": ("S", "Poison applied to enemies"),
    "discard": ("C", "cards discarded from the hand"),
    "focus": ("S", "Focus the player gains"),
    "dex": ("S", "Dexterity the player gains"),
    "energy_next": ("C", "energy gained at the start of the next turn"),
    "draw_next": ("C", "extra cards drawn at the start of the next turn"),
    "evoke": ("C", "evokes of the next orb"),
    "mantra": ("S", "Mantra gained"),
    "scry": ("C", "cards scried"),
    "artifact": ("S", "Artifact the player gains"),
    "intangible": ("S", "Intangible the player gains (turns)"),
}
EFFECT_FLAGS = {
    "exh_all": "exhausts every card of a kind in hand",
    "random_tgt": "its targets are chosen at random",
    "cond": "has a play condition or a conditional effect",
    "scales": "a number on it depends on the combat state",
    "temp": "its effect ends with the turn",
    # Draft 16: ten flags, after today's.
    "orb_lightning": "an orb it channels is Lightning",
    "orb_frost": "an orb it channels is Frost",
    "orb_dark": "an orb it channels is Dark",
    "orb_plasma": "an orb it channels is Plasma",
    "wrath": "puts the player in Wrath",
    "calm": "puts the player in Calm",
    "exit_stance": "takes the player out of their stance",
    "discard_all": "discards every card of a kind in hand",
    "end_turn": "ends the turn when played",
    "shiv": "the cards it creates are Shivs",
}

D, B, M = "D", "B", "M"
# The cards of the vocabulary before the multi-character port (red, colorless, curses, statuses) are its first
# PRE_PORT_CARDS ids; the port appended the other characters' after them (green, blue, purple, their temp and option
# cards). From draft 16 every card id has an entry below. The constant stays for its readers (`whatif`'s card types, the
# switch migration's id-range assert); no appended id reaches an Ironclad observation.
PRE_PORT_CARDS = 133
CARD_EFFECTS: dict[str, dict] = {
    # ---- red ----
    "Anger": {"dmg": D, "gen": 1},
    "Armaments": {"block": B},
    "Barricade": {},
    "Bash": {"dmg": D, "vuln": M},
    "Battle Trance": {"draw": M},
    "Berserk": {},
    "Blood for Blood": {"dmg": D, "scales": 1},
    "Bloodletting": {"hp_loss": 3, "energy": M},
    "Bludgeon": {"dmg": D},
    "Body Slam": {"dmg": D, "scales": 1},
    "Brutality": {},
    "Burning Pact": {"exh": 1, "draw": M},
    "Carnage": {"dmg": D},
    "Clash": {"dmg": D, "cond": 1},
    "Cleave": {"dmg": D},
    "Clothesline": {"dmg": D, "weak": M},
    "Combust": {},
    "Corruption": {},
    "Dark Embrace": {},
    "Defend_R": {"block": B},
    "Demon Form": {},
    "Disarm": {"enemy_str": M},
    "Double Tap": {},
    "Dropkick": {"dmg": D, "energy": 1, "draw": 1, "cond": 1},
    "Dual Wield": {"gen": M},
    "Entrench": {"scales": 1},
    "Evolve": {},
    "Exhume": {"gen": 1},
    "Feed": {"dmg": D, "cond": 1},
    "Feel No Pain": {},
    "Fiend Fire": {"dmg": D, "exh_all": 1, "scales": 1},
    "Fire Breathing": {},
    "Flame Barrier": {"block": B, "temp": 1},
    "Flex": {"str": M, "temp": 1},
    "Ghostly Armor": {"block": B},
    "Havoc": {"random_tgt": 1},
    "Headbutt": {"dmg": D},
    "Heavy Blade": {"dmg": D, "scales": 1},
    "Hemokinesis": {"dmg": D, "hp_loss": M},
    "Immolate": {"dmg": D, "status": 1},
    "Impervious": {"block": B},
    "Infernal Blade": {"gen": 1},
    "Inflame": {"str": M},
    "Intimidate": {"weak": M},
    "Iron Wave": {"dmg": D, "block": B},
    "Juggernaut": {},
    "Limit Break": {"scales": 1},
    "Metallicize": {},
    "Offering": {"hp_loss": 6, "energy": 2, "draw": M},
    "Perfected Strike": {"dmg": D, "scales": 1},
    "Pommel Strike": {"dmg": D, "draw": M},
    "Power Through": {"block": B, "status": 2},
    "Pummel": {"dmg": D, "hits": M},
    "Rage": {"temp": 1},
    "Rampage": {"dmg": D, "scales": 1},
    "Reaper": {"dmg": D},
    "Reckless Charge": {"dmg": D, "status": 1},
    "Rupture": {},
    "Searing Blow": {"dmg": D},
    "Second Wind": {"block": B, "exh_all": 1, "scales": 1},
    "Seeing Red": {"energy": 2},
    "Sentinel": {"block": B},
    "Sever Soul": {"dmg": D, "exh_all": 1},
    "Shockwave": {"weak": M, "vuln": M},
    "Shrug It Off": {"block": B, "draw": 1},
    "Spot Weakness": {"str": M, "cond": 1},
    "Strike_R": {"dmg": D},
    "Sword Boomerang": {"dmg": D, "hits": M, "random_tgt": 1},
    "Thunderclap": {"dmg": D, "vuln": 1},
    "True Grit": {"block": B, "exh": 1},
    "Twin Strike": {"dmg": D, "hits": 2},
    "Uppercut": {"dmg": D, "weak": M, "vuln": M},
    "Warcry": {"draw": M},
    "Whirlwind": {"dmg": D, "scales": 1},
    "Wild Strike": {"dmg": D, "status": 1},
    # ---- colorless (not dealable before M4; annotated so the table is complete) ----
    "Apotheosis": {},
    "Bandage Up": {"heal": M},
    "Bite": {"dmg": D, "heal": M},
    "Blind": {"weak": M},
    "Chrysalis": {"gen": M},
    "Dark Shackles": {"enemy_str": M, "temp": 1},
    "Deep Breath": {"draw": M},
    "Discovery": {"gen": 1},
    "Dramatic Entrance": {"dmg": D},
    "Enlightenment": {},
    "Finesse": {"block": B, "draw": 1},
    "Flash of Steel": {"dmg": D, "draw": 1},
    "Forethought": {},
    "Ghostly": {"intangible": 1},  # Apparition; draft 16: a new key (zero at the switch migration)
    "Good Instincts": {"block": B},
    "HandOfGreed": {"dmg": D, "cond": 1},
    "Impatience": {"draw": M, "cond": 1},
    "J.A.X.": {"hp_loss": 3, "str": M},
    "Jack Of All Trades": {"gen": (1, 2)},
    "Madness": {},
    "Magnetism": {},
    "Master of Strategy": {"draw": M},
    "Mayhem": {},
    "Metamorphosis": {"gen": M},
    "Mind Blast": {"dmg": D, "scales": 1},
    "Panacea": {"artifact": M},  # draft 16: a new key (zero at the switch migration)
    "Panache": {},
    "PanicButton": {"block": B},
    "Purity": {"exh": M},
    "RitualDagger": {"dmg": D, "cond": 1, "scales": 1},
    "Sadistic Nature": {},
    "Secret Technique": {"gen": 1, "cond": 1},
    "Secret Weapon": {"gen": 1, "cond": 1},
    "Swift Strike": {"dmg": D},
    "The Bomb": {},
    "Thinking Ahead": {"draw": 2},
    "Transmutation": {"scales": 1},
    "Trip": {"vuln": M},
    "Violence": {"draw": M},
    # ---- curses ----
    "AscendersBane": {},
    "Clumsy": {},
    "CurseOfTheBell": {},
    "Decay": {"hp_loss": 2},
    "Doubt": {},
    "Injury": {},
    "Necronomicurse": {},
    "Normality": {},
    "Pain": {"hp_loss": 1},
    "Parasite": {},
    "Pride": {},
    "Regret": {"scales": 1},
    "Shame": {},
    "Writhe": {},
    # ---- statuses ----
    "Burn": {"hp_loss": M},
    "Dazed": {},
    "Slimed": {},
    "Void": {},
    "Wound": {},
    # Draft 16 (the switch): the cards the multi-character port appended, ids 134 to 372, from the effects proposal
    # (docs/research/2026-11-22-multichar/effects/rows.py.txt; decided by the user 2026-11-22). Keyed by the game's card
    # id; the class name is in a comment where it differs. Today's keys and flags are used as the rows above use them, then
    # the new ones. With `scales`, a key holds the per-unit number (per X, per orb, per card: Malaise, Tempest, Collect).
    # A power card's recurring effect has no key (its identity and raw magic carry it, as Demon Form's above).
    # ---- green (Silent) ----
    "A Thousand Cuts": {},
    "Accuracy": {},
    "Acrobatics": {"draw": M, "discard": 1},
    "Adrenaline": {"energy": (1, 2), "draw": 2},
    "After Image": {},
    "Venomology": {},  # Alchemize
    "All Out Attack": {"dmg": D, "discard": 1},
    "Backflip": {"block": B, "draw": 2},
    "Backstab": {"dmg": D},
    "Bane": {"dmg": D, "cond": 1},
    "Blade Dance": {"gen": M, "shiv": 1},
    "Blur": {"block": B},
    "Bouncing Flask": {"random_tgt": 1, "poison": 3},
    "Bullet Time": {"temp": 1},
    "Burst": {},
    "Calculated Gamble": {"draw": 1, "scales": 1, "discard_all": 1},
    "Caltrops": {},
    "Catalyst": {"scales": 1},
    "Choke": {"dmg": D, "temp": 1},
    "Cloak And Dagger": {"block": B, "gen": M, "shiv": 1},
    "Concentrate": {"energy": 2, "discard": M},
    "Corpse Explosion": {"poison": M},
    "Crippling Poison": {"weak": 2, "poison": M},
    "Dagger Spray": {"dmg": D, "hits": 2},
    "Dagger Throw": {"dmg": D, "draw": 1, "discard": 1},
    "Dash": {"dmg": D, "block": B},
    "Deadly Poison": {"poison": M},
    "Defend_G": {"block": B},  # Defend_Green
    "Deflect": {"block": B},
    "Die Die Die": {"dmg": D},
    "Distraction": {"gen": 1},
    "Dodge and Roll": {"block": B},
    "Doppelganger": {"scales": 1, "energy_next": 1, "draw_next": 1},
    "Endless Agony": {"dmg": D, "gen": 1},
    "Envenom": {},
    "Escape Plan": {"draw": 1, "block": B, "cond": 1},
    "Eviscerate": {"dmg": D, "hits": 3, "scales": 1},
    "Expertise": {"draw": 1, "scales": 1},
    "Finisher": {"dmg": D, "scales": 1},
    "Flechettes": {"dmg": D, "scales": 1},
    "Flying Knee": {"dmg": D, "energy_next": 1},
    "Footwork": {"dex": M},
    "Glass Knife": {"dmg": D, "hits": 2, "scales": 1},
    "Grand Finale": {"dmg": D, "cond": 1},
    "Heel Hook": {"dmg": D, "energy": 1, "draw": 1, "cond": 1},
    "Infinite Blades": {},
    "Leg Sweep": {"weak": M, "block": B},
    "Malaise": {"enemy_str": 1, "weak": 1, "scales": 1},
    "Masterful Stab": {"dmg": D, "scales": 1},
    "Neutralize": {"dmg": D, "weak": M},
    "Night Terror": {"gen": M},  # Nightmare
    "Noxious Fumes": {},
    "Outmaneuver": {"energy_next": (2, 3)},
    "Phantasmal Killer": {},
    "PiercingWail": {"enemy_str": M, "temp": 1},
    "Poisoned Stab": {"dmg": D, "poison": M},
    "Predator": {"dmg": D, "draw_next": 2},
    "Prepared": {"draw": M, "discard": M},
    "Quick Slash": {"dmg": D, "draw": 1},
    "Reflex": {"draw": M, "cond": 1},
    "Riddle With Holes": {"dmg": D, "hits": 5},
    "Setup": {},
    "Skewer": {"dmg": D, "scales": 1},
    "Slice": {"dmg": D},
    "Underhanded Strike": {"dmg": D, "energy": 2, "cond": 1},  # SneakyStrike
    "Storm of Steel": {"gen": 1, "scales": 1, "discard_all": 1, "shiv": 1},
    "Strike_G": {"dmg": D},  # Strike_Green
    "Sucker Punch": {"dmg": D, "weak": M},
    "Survivor": {"block": B, "discard": 1},
    "Tactician": {"energy": M, "cond": 1},
    "Terror": {"vuln": 99},
    "Tools of the Trade": {},
    "Unload": {"dmg": D, "discard_all": 1},
    "Well Laid Plans": {},
    "Wraith Form v2": {"intangible": M},  # WraithForm
    # ---- blue (Defect) ----
    "Aggregate": {"energy": 1, "scales": 1},
    "All For One": {"dmg": D, "gen": 1, "scales": 1},
    "Amplify": {},
    "Auto Shields": {"block": B, "cond": 1},
    "Ball Lightning": {"dmg": D, "channel": M, "orb_lightning": 1},
    "Barrage": {"dmg": D, "scales": 1},
    "Beam Cell": {"dmg": D, "vuln": M},
    "Biased Cognition": {"focus": M},
    "Blizzard": {"dmg": D, "scales": 1},  # its base damage is written by applyPowers (magic x the Frost channelled this combat): the live column
    "BootSequence": {"block": B},
    "Buffer": {},
    "Capacitor": {},
    "Chaos": {"channel": M},
    "Chill": {"scales": 1, "channel": M, "orb_frost": 1},
    "Gash": {"dmg": D, "scales": 1},  # Claw
    "Cold Snap": {"dmg": D, "channel": M, "orb_frost": 1},
    "Compile Driver": {"dmg": D, "draw": M, "scales": 1},
    "Conserve Battery": {"block": B, "energy_next": 1},
    "Consume": {"focus": M},
    "Coolheaded": {"draw": M, "channel": 1, "orb_frost": 1},
    "Core Surge": {"dmg": D, "artifact": M},
    "Creative AI": {},
    "Darkness": {"channel": M, "orb_dark": 1},
    "Defend_B": {"block": B},  # Defend_Blue
    "Defragment": {"focus": M},
    "Doom and Gloom": {"dmg": D, "channel": M, "orb_dark": 1},
    "Double Energy": {"scales": 1},
    "Dualcast": {"evoke": 2},
    "Echo Form": {},
    "Electrodynamics": {"channel": M, "orb_lightning": 1},
    "Undo": {"block": B},  # Equilibrium
    "FTL": {"dmg": D, "draw": 1, "cond": 1},
    "Fission": {"energy": 1, "draw": M, "scales": 1, "evoke": (0, 1)},
    "Force Field": {"block": B, "scales": 1},
    "Fusion": {"channel": M, "orb_plasma": 1},
    "Genetic Algorithm": {"block": B, "scales": 1},  # its base block is written by applyPowers (the card's misc): the live column
    "Glacier": {"block": B, "channel": M, "orb_frost": 1},
    "Go for the Eyes": {"dmg": D, "weak": M, "cond": 1},
    "Heatsinks": {},
    "Hello World": {},
    "Hologram": {"block": B, "gen": 1},
    "Hyperbeam": {"dmg": D},
    "Leap": {"block": B},
    "Lockon": {"dmg": D},
    "Loop": {},
    "Machine Learning": {},
    "Melter": {"dmg": D},
    "Meteor Strike": {"dmg": D, "channel": M, "orb_plasma": 1},
    "Multi-Cast": {"scales": 1, "evoke": 1},
    "Steam Power": {"draw": M, "status": 1},  # Overclock
    "Rainbow": {"channel": 3, "orb_lightning": 1, "orb_frost": 1, "orb_dark": 1},
    "Reboot": {"draw": M},
    "Rebound": {"dmg": D},
    "Redo": {"evoke": 1, "channel": 1},  # Recursion
    "Recycle": {"exh": 1, "energy": 1, "scales": 1},
    "Reinforced Body": {"block": B, "scales": 1},
    "Reprogram": {"str": M, "dex": M},
    "Rip and Tear": {"dmg": D, "hits": M, "random_tgt": 1},
    "Scrape": {"dmg": D, "draw": M, "cond": 1},
    "Seek": {"gen": M},
    "Self Repair": {},
    "Skim": {"draw": M},
    "Stack": {"block": B, "scales": 1},  # its base block is written by applyPowers (the discard pile's size, +3 upgraded): the live column
    "Static Discharge": {},
    "Steam": {"block": B, "scales": 1},  # SteamBarrier
    "Storm": {},
    "Streamline": {"dmg": D, "scales": 1},
    "Strike_B": {"dmg": D},  # Strike_Blue
    "Sunder": {"dmg": D, "energy": 3, "cond": 1},
    "Sweeping Beam": {"dmg": D, "draw": M},
    "Tempest": {"scales": 1, "channel": 1, "orb_lightning": 1},
    "Thunder Strike": {"dmg": D, "random_tgt": 1, "scales": 1},  # one hit on a random enemy per Lightning channelled this combat
    "Turbo": {"energy": M, "status": 1},
    "White Noise": {"gen": 1},
    "Zap": {"channel": M, "orb_lightning": 1},
    # ---- purple (Watcher) ----
    "Alpha": {"gen": 1},
    "BattleHymn": {},
    "Blasphemy": {},
    "BowlingBash": {"dmg": D, "scales": 1},
    "Brilliance": {"dmg": D, "scales": 1},
    "CarveReality": {"dmg": D, "gen": 1},
    "Collect": {"gen": 1, "scales": 1},
    "Conclude": {"dmg": D, "end_turn": 1},
    "ConjureBlade": {"gen": 1, "scales": 1},
    "Consecrate": {"dmg": D},
    "Crescendo": {"wrath": 1},
    "CrushJoints": {"dmg": D, "vuln": M, "cond": 1},
    "CutThroughFate": {"dmg": D, "draw": 1, "scry": M},
    "DeceiveReality": {"block": B, "gen": 1},
    "Defend_P": {"block": B},  # Defend_Watcher
    "DeusExMachina": {"gen": M},
    "DevaForm": {},
    "Devotion": {},
    "EmptyBody": {"block": B, "exit_stance": 1},
    "EmptyFist": {"dmg": D, "exit_stance": 1},
    "EmptyMind": {"draw": M, "exit_stance": 1},
    "Eruption": {"dmg": D, "wrath": 1},
    "Establishment": {},
    "Evaluate": {"block": B, "gen": 1},
    "Fasting2": {"str": M, "dex": M},  # Fasting
    "FearNoEvil": {"dmg": D, "cond": 1, "calm": 1},
    "FlurryOfBlows": {"dmg": D},
    "FlyingSleeves": {"dmg": D, "hits": 2},
    "FollowUp": {"dmg": D, "energy": 1, "cond": 1},
    "ForeignInfluence": {"gen": 1},
    "Wireheading": {},  # Foresight
    "Halt": {"block": B, "cond": 1},
    "Indignation": {"vuln": M, "cond": 1, "wrath": 1},
    "InnerPeace": {"draw": M, "cond": 1, "calm": 1},
    "Judgement": {"cond": 1},
    "JustLucky": {"dmg": D, "block": B, "scry": M},
    "LessonLearned": {"dmg": D, "cond": 1},
    "LikeWater": {},
    "MasterReality": {},
    "Meditate": {"gen": M, "calm": 1, "end_turn": 1},
    "MentalFortress": {},
    "Nirvana": {},
    "Omniscience": {},
    "Perseverance": {"block": B, "scales": 1},
    "Pray": {"gen": 1, "mantra": M},
    "PathToVictory": {},  # PressurePoints
    "Prostrate": {"block": B, "mantra": M},
    "Protect": {"block": B},
    "Ragnarok": {"dmg": D, "hits": M, "random_tgt": 1},
    "ReachHeaven": {"dmg": D, "gen": 1},
    "Adaptation": {},  # Rushdown
    "Sanctity": {"block": B, "draw": M, "cond": 1},
    "SandsOfTime": {"dmg": D, "scales": 1},
    "SashWhip": {"dmg": D, "weak": M, "cond": 1},
    "Scrawl": {"draw": 1, "scales": 1},
    "SignatureMove": {"dmg": D, "cond": 1},
    "Vengeance": {"draw_next": M},  # SimmeringFury
    "SpiritShield": {"block": B, "scales": 1},  # its base block is written by applyPowers (magic x the other cards in hand): the live column (LIVE_SOURCES)
    "Strike_P": {"dmg": D},  # Strike_Purple
    "Study": {},
    "Swivel": {"block": B},
    "TalkToTheHand": {"dmg": D},
    "Tantrum": {"dmg": D, "hits": M, "wrath": 1},
    "ThirdEye": {"block": B, "scry": M},
    "ClearTheMind": {"calm": 1},  # Tranquility
    "Vault": {"end_turn": 1},
    "Vigilance": {"block": B, "calm": 1},
    "Wallop": {"dmg": D},
    "WaveOfTheHand": {"temp": 1},
    "Weave": {"dmg": D},
    "WheelKick": {"dmg": D, "draw": M},
    "WindmillStrike": {"dmg": D, "scales": 1},
    "Wish": {},  # no key on purpose: its damage and block columns hold the options' Strength and Plated Armor
    "Worship": {"mantra": M},
    "WreathOfFlame": {},
    # ---- temp cards ----
    "Beta": {"gen": 1},
    "Expunger": {"dmg": D, "hits": M},  # its magic is its hit count, set per instance (setX): the live column (LIVE_SOURCES)
    "Insight": {"draw": M},
    "Miracle": {"energy": (1, 2)},
    "Omega": {},
    "Safety": {"block": B},
    "Shiv": {"dmg": D},
    "Smite": {"dmg": D},
    "ThroughViolence": {"dmg": D},
    # ---- option cards ----
    "BecomeAlmighty": {"str": M},
    "Calm": {"calm": 1},  # ChooseCalm
    "Wrath": {"wrath": 1},  # ChooseWrath
    "FameAndFortune": {},
    "LiveForever": {},
}
# Rows that read a column the card's definition leaves unset: the game writes it per instance (Spirit Shield's base block
# in applyPowers, Expunger's magic in setX) and the observation exports the live fields (`cards.base_block`,
# `cards.magic`). Card -> the key; `gen_tables` accepts a D / B / M read of an unset column for these alone.
LIVE_SOURCES = {"SpiritShield": "block", "Expunger": "hits"}

# What a power's amount counts, for the powers the engine implements (the rest are later acts or
# other characters; their encoding is the same).
POWER_AMOUNT = {
    "Anger": "Strength gained per skill the player plays (Gremlin Nob's Enrage)",
    "Angry": "Strength gained when hit (Mad Gremlin)",
    "Artifact": "debuffs negated",
    "Barricade": "none (-1)",
    "Berserk": "energy per turn",
    "Brutality": "cards drawn and HP lost per turn",
    "Buffer": "HP losses prevented",
    "Combust": "damage to all enemies per turn; amount2 = HP lost per turn",
    "Confusion": "none (-1)",
    "Corruption": "none (-1)",
    "Curl Up": "block gained on the first hit",
    "Dark Embrace": "cards drawn per exhaust",
    "Demon Form": "Strength gained per turn",
    "DexLoss": "Dexterity lost at end of turn",
    "Dexterity": "Dexterity (signed)",
    "Double Tap": "attacks still to be played twice",
    "DuplicationPower": "cards still to be played twice",
    "Entangled": "turns",
    "Evolve": "cards drawn per status drawn",
    "Feel No Pain": "block per exhaust",
    "Fire Breathing": "damage to all per status or curse drawn",
    "Flame Barrier": "damage dealt back per hit this turn",
    "Flex": "Strength lost at end of turn",
    "Frail": "turns",
    "Intangible": "turns (no in-scope source: Apparition applies IntangiblePlayer; Nemesis and the Hauntings are out of scope)",
    "IntangiblePlayer": "turns",
    "Juggernaut": "damage to a random enemy per block gain",
    "Magnetism": "random colorless cards added to the hand per turn",
    "Mayhem": "top cards of the draw pile played per turn",
    "Metallicize": "block per turn",
    "Minion": "none (-1); the monster leaves when its master dies (Gremlin Leader's gremlins)",
    "Mode Shift": "damage left before The Guardian shifts",
    "Next Turn Block": "block next turn",
    "No Draw": "none (-1)",
    "NoBlockPower": "turns without block from cards",
    "Painful Stabs": "none (-1); a Wound into the discard pile per unblocked attack hit (Book of Stabbing)",
    "Panache": "cards still to be played this turn before it deals its damage to all enemies (5 down to 1); amount2 = that damage",
    "Pen Nib": "the next attack deals double damage",
    "Plated Armor": "block per turn; drops by 1 per unblocked hit",
    "Rage": "block per attack played this turn",
    "Regeneration": "HP healed per turn; drops by 1 each turn",
    "Ritual": "Strength gained per turn",
    "Rupture": "Strength gained per HP loss from a card",
    "Sadistic": "damage dealt per debuff the player applies to an enemy",
    "Shackled": "Strength the monster regains at the end of its turn (Dark Shackles)",
    "Sharp Hide": "damage dealt back per attack played",
    "Split": "none (-1)",
    "Stasis": "none (-1); the card it holds is powers.card_id (draft 9)",
    "Spore Cloud": "Vulnerable applied to the player on death",
    "Strength": "Strength (signed)",
    "TheBomb": "turns until it explodes; amount2 = the damage it deals to all enemies",
    "Thievery": "gold stolen per hit",
    "Thorns": "damage dealt back per hit",
    "Vigor": "damage added to the next attack",
    "Vulnerable": "turns",
    "Weakened": "turns",
    # Acts 2-3 (M5; the first users ported by the M5 tracks).
    "Compulsive": "none (-1); Reactive: the Writhing Mass rerolls its intent when hit",
    "Constricted": "damage the player takes at the end of each turn (Spire Growth)",
    "Curiosity": "Strength the Awakened One gains per power card the player plays",
    "Draw Reduction": "turns of drawing one card fewer (Time Eater's Ripple)",
    "Explosive": "turns until the Exploder explodes for 30 damage",
    "Fading": "turns until the Transient dies",
    "Flight": "hits left before Byrd falls; it halves attack damage while airborne",
    "Generic Strength Up Power": "Strength gained per turn (Orb Walker)",
    "Hex": "Dazed shuffled into the draw pile per non-attack card the player plays (Chosen)",
    "Life Link": "none (-1); Regrow: a Darkling revives two turns after its death while another lives",
    "Malleable": "block gained when hit, +1 per hit this turn (back to its base at the turn's end)",
    "Regenerate": "HP healed at the end of each turn (Awakened One)",
    "Shifting": "none (-1); the Transient loses Strength equal to the unblocked damage it takes, for the turn",
    "Slow": "cards played this turn: each makes the owner take 10% more attack damage (Giant Head)",
    "Time Warp": "cards played this turn toward 12, at which the Time Eater ends the player's turn and gains 2 Strength",
    "Unawakened": "none (-1); the Awakened One's first phase",
    # Act 4 (the final act, A4-K).
    "BackAttack": "none (-1); the monster behind the Surrounded player: its attacks deal 50% more",
    "BeatOfDeath": "damage the player takes per card played (the Corrupt Heart)",
    "Invincible": "HP the owner can still lose this turn (the Corrupt Heart; back to its maximum each turn)",
    "Surrounded": "none (-1); the player between Spire Shield and Spire Spear; scalars.facing_left says which side it faces (draft 10)",
    # The other characters' powers (the multi-character port; draft 16), by id: the engine implements each. The orbs' own
    # state is the ORB tokens'; Focus, Lock-On and Mantra are powers like any other.
    "Accuracy": "damage added to every Shiv",
    "Adaptation": "cards drawn on entering Wrath (Rushdown)",
    "After Image": "block gained per card played",
    "Amplify": "power cards still to be played twice this turn",
    "BattleHymn": "Smites added to the hand per turn (Battle Hymn)",
    "Bias": "Focus lost per turn (Biased Cognition)",
    "BlockReturnPower": "block the player gains per attack hit on the owner (Talk to the Hand)",
    "Blur": "turns of keeping block at the turn's start",
    "Burst": "skills still to be played twice this turn",
    "Choked": "HP the owner loses per card the player plays this turn (Choke)",
    "Collect": "turns still to start with a Miracle+ added to the hand",
    "Controlled": "block gained per stance change (Mental Fortress)",
    "CorpseExplosionPower": "times the owner's max HP is dealt as damage to all enemies when it dies (1 per Corpse Explosion)",
    "Creative AI": "random power cards added to the hand per turn",
    "DevaForm": "energy added to the per-turn gain after each turn's start; amount2 = the energy gained at the next turn's start (energyGainAmount; schema 2.0)",
    "DevotionPower": "Mantra gained per turn (Devotion)",
    "Double Damage": "turns of double attack damage (Phantasmal Killer)",
    "Draw": "extra cards drawn per turn (Machine Learning)",
    "Draw Card": "extra cards drawn next turn (Predator, Doppelganger, Simmering Fury)",
    "Echo Form": "cards played twice per turn (the first ones played each turn); amount2 = cards already doubled this turn (cardsDoubledThisTurn; schema 2.0)",
    "Electro": "none (-1); Lightning orbs hit all enemies (Electrodynamics)",
    "EndTurnDeath": "none (-1); the player dies at the start of the next turn (Blasphemy)",
    "Energized": "energy gained next turn (Outmaneuver, Flying Knee, Doppelganger)",
    "EnergizedBlue": "energy gained next turn (Charge Battery)",
    "EnergyDownPower": "energy lost at the start of each turn (Fasting)",
    "Envenom": "Poison applied per unblocked attack hit",
    "Equilibrium": "turns of retaining the hand at the turn's end (ethereal cards excepted)",
    "EstablishmentPower": "cost reduction, for the combat, of each card retained at the turn's end (Establishment)",
    "Focus": "Focus (signed)",
    "FreeAttackPower": "attacks still to be played at no energy cost (Swivel)",
    "Heatsink": "cards drawn per power card played (Heatsinks)",
    "Hello": "random common cards added to the hand per turn (Hello World)",
    "Infinite Blades": "Shivs added to the hand per turn",
    "LikeWaterPower": "block gained at the turn's end if in Calm (Like Water)",
    "Lockon": "turns; orbs deal 50% more damage to the owner (Lock-On, from Bullseye)",
    "Loop": "times the next orb to evoke (orb slot 0) triggers its passive at the start of each turn",
    "Mantra": "Mantra held; on reaching 10 the player enters Divinity and loses 10 of it",
    "MasterRealityPower": "none (-1); cards created in combat are upgraded (Master Reality)",
    "Night Terror": "copies of the held card added to the hand at the next turn's start (Nightmare); the card it holds is powers.card_id (schema 2.0)",
    "Nirvana": "block gained per Scry",
    "Noxious Fumes": "Poison applied to all enemies per turn",
    "OmegaPower": "damage to all enemies at the end of each turn (Omega)",
    "PathToVictoryPower": "Mark: HP the owner loses each time Pressure Points is played",
    "Phantasmal": "turns still to start with double attack damage: each turn's start turns one into Double Damage (Phantasmal Killer)",
    "Poison": "HP lost at the start of the owner's turn; drops by 1 each turn",
    "Rebound": "cards still to go on top of the draw pile when played this turn (a power card uses one up)",
    "Repair": "HP healed at the end of combat (Self Repair)",
    "Retain Cards": "cards the player may retain at the end of each turn (Well-Laid Plans)",
    "StaticDischarge": "Lightning orbs channeled per unblocked attack hit taken (Static Discharge)",
    "Storm": "Lightning orbs channeled per power card played",
    "Study": "Insights shuffled into the draw pile at the end of each turn",
    "Thousand Cuts": "damage to all enemies per card played (A Thousand Cuts)",
    "Tools Of The Trade": "cards drawn, then as many discarded, at the start of each turn",
    "WaveOfTheHandPower": "Weak applied to all enemies per block gain this turn (Wave of the Hand)",
    "WireheadingPower": "cards scried at the start of each turn (Foresight)",
    "Wraith Form v2": "Dexterity change at the end of each turn, negative: -1 per Wraith Form played",
    "WrathNextTurnPower": "none (-1); the player enters Wrath at the start of the next turn (Simmering Fury)",
}
