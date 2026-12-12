"""The combat exit term ``C + W(y') - W(y°)`` (``ppo.py --combat-exit const_diff``; the user's decision,
2026-10-10; notes/design.md "The combat exit term C + W(y') - W(y°) (2026-10-10)").

Under ``--chains semi`` the combat chain's reward at the step that leaves a fight alive (the next
decision ``y'`` is out of combat and the episode goes on) was ``c_W * W(y')``. ``W(y')`` prices the
persistent state the fight changed (potions used, max HP) but also the luck of the reward screen
(its cards, potion and relic items), which no combat action can affect: on the K 4 run's 249M
checkpoint the screen's luck moves ``W(y')`` with sd 0.17 (13 HP at 1/80 per HP) while a potion used
costs about 0.054 (runs/analysis/2026-10-10-screen-luck). The new exit term

    C + W(y') - W(y°)

prices the fight's externality alone: ``y°`` is ``y'`` with the **persistent state reset to its
pre-fight values** for the items of ``--combat-exit-reset`` (``potions,max_hp`` by default, the user's
first iteration; ``gold`` and ``deck`` since 2026-10-13, notes/design.md "The exit term's gold and
deck resets (2026-10-13)"), so the screen's luck is in both terms and cancels (sd 0.028 left). ``C``
(``--combat-exit-const``, 3.0) is a constant: V's level, nothing else.

**y°** (`ExitSnapshots.ycirc`; the probe's ``ycirc`` + ``set_options``, validated on 71,036 real
screens: with nothing changed y° is y' byte for byte):

- ``potions``: the ``potions`` table := the snapshot's; the potion verbs' mask bits
  ``mask[USE_POTION_BASE : SELECT_CARD_BASE]`` (use and discard; the mask decides which ACTION tokens
  exist, so it feeds W) := the snapshot's; each REWARD option row whose ``content_id`` is the potion
  reward type gets ``enabled`` := 1 if y° has a free potion slot (``slot_exists != 0`` and
  ``potion_id == 0``) or the player holds Sozu (a potion item is claimable then:
  ``combat_reward_screen::legal``), else 0, and its CHOOSE_OPTION mask bit := ``(enabled != 0) & (kind
  != 0)``. Only those rows' bits are recomputed: the env writes every option row's ``enabled`` from
  its mask bit (``option_enabled``), so the probe's recomputation of all 32 rows' bits leaves the
  other rows as they are; recomputing them alone gives the probe's y° on every screen where that
  identity holds, and no spurious difference where it would not.
  **Under the env's reward-potion rule** (``"sts": {"auto_claim_potions": true}``, 2026-10-20; the
  tracker's ``auto_potions``, which its owner sets from the env config): the env claims the reward's
  potion before y', so it sits in y''s potions and no longer on the screen, where it was in both y'
  and y° and cancelled. To keep the term's meaning, y° also takes the potions **the exit step
  gained**: each slot of y' that holds a potion other than the fight's last combat row's in that
  slot (``before``, the row the exit step left: the caller's; slots never shift: `obtainPotion`
  fills the first empty slot and `removePotion` leaves an empty slot in place,
  J:characters/AbstractPlayer.java:2434, 2737; the env's claims: nothing else gains a potion in
  that step; only a claim of the very id the exit step's own drink took from that same slot is
  missed) goes, in y''s slot order, into y°'s free slots in slot order (each with its ``potions``
  row and its potion verbs' mask bits from y'), as many as fit. So the drop's luck cancels where the pre-fight slots had room; where a drink in
  the fight freed the slot the claim filled, the refill stays priced, as before. The callers: the
  trainer's leave steps (the step's own row) and truncated steps (the cut step's row),
  `critic_rows` (the previous row), the search's combat lines (each line's parent row: the root's,
  or the wave before's ``potions``) and the bridge's. A caller without ``before`` (or the rule off)
  gets the y° of before.
  **Under the env's discard rule** (``"sts": {"discard_only_for_waiting_potion": true}``, the user's
  rule of 2026-10-29, on by default since 2026-11-02; the tracker's ``discard_rule``, set by its owner from the env
  config, `rewards.discard_only_for_waiting_potion`; `WaitingPotionRule`): the env lists a slot's
  DISCARD_POTION only with every slot full, no Sozu and a potion waiting at the decision, so after
  the potions are put back the DISCARD bits and ``can_discard`` of every slot of a rewritten row are
  recomputed by the same rule on the rewritten tables (a slot restored into a belt with room: no
  discard; a belt full again with the potion item waiting: every held slot), as the env would
  write the row. The waiting potion is read from the row's own tables (`WaitingPotionRule.waits`):
  a REWARD row of the potion type (claimed or not), a SHOP_POTION row whose shown price ``p0`` the
  gold covers, Knowing Skull's potion ask (an EVENT row of that event with the ask's label), and in
  combat the env's one source (since 2026-11-23): at a COMBAT_TURN row an Alchemize (the Silent's)
  in the hand whose PLAY the row's mask holds (y' and x0 rows are out of combat, so it never acts
  there; the rule reads the row's ``cards`` where a caller hands it a combat row). One
  approximation against the env: a SHOP_POTION row stays listed once its potion is sold (no column
  says so), so a sold-out slot reads as waiting; a y' row is never a shop screen (no fight ends on
  one), and an x0 row is a shop screen only without the afterstate nodes, so no default
  configuration meets it. Off, the bits of before.
- ``max_hp``: ``scalars.max_hp`` := the snapshot's; ``scalars.hp`` := ``min(hp, max_hp)`` (HP itself
  is not reset: the combat chain's own HP term prices it).
- ``gold``: ``scalars.gold`` := the snapshot's, the gold at the fight's first decision (below). It
  prices the gold a thief escaped with (Looter, Mugger) and Hand of Greed's gold, and also **the
  fight's gold reward**: the env claims every GOLD and STOLEN_GOLD reward item before the agent sees
  the screen (DESIGN §6's convention, the env's ``forced_action``), so y''s gold is the pre-fight
  gold minus what was stolen plus the room's reward
  (10-20 in a hallway, 25-35 at an elite, 95-105 from a boss, three quarters of it from A13; Golden
  Idol's quarter on top) plus what killed thieves returned (a dead thief's STOLEN_GOLD item: exactly
  what it took, no bonus). So ``y'.gold - y°.gold`` is reward + returned - stolen + Hand of Greed: a
  thief killed costs nothing (whatever it took came back), one that escaped costs its loot and, in a
  hallway, the room's reward too (`AbstractRoom.update` pays a MonsterRoom's gold only when no
  monster escaped, J:rooms/AbstractRoom.java:331). Otherwise the reward's gold is luck of the screen
  that stays in the term (y' keeps no trace of the claimed item apart from the gold itself, so it
  cannot be set back): a few gold of spread on the room's level (a hallway's and an elite's drawn
  from treasureRng, which no combat action draws: the same in every line of a search's world), so it
  moves V's level per room, not one combat action against another. So under ``gold`` almost every
  exit's y° differs (one more pass each), not only the thefts'.
- ``deck``: the ``cards`` and ``cards_b`` rows with ``loc`` DECK := the snapshot's (its deck rows, in
  their order); ``scalars.deck_size`` := the snapshot's. Out of combat the encoder writes the master
  deck as sorted groups after every other card row (a reward screen's OFFER_REWARD rows, a grid's or
  a shop's rows; ``encode``'s section 3), so y° keeps y''s other rows where they are, writes the
  snapshot's deck rows from y''s first deck row on (with none, after its last written row) and
  zeroes the rows after them: a row count that differs (Writhing Mass's Parasite: a new group, or a
  curse group's ``count`` up; Lesson Learned's upgrade: a group split or moved) becomes the env's own
  encoding of the pre-fight deck on that screen. It prices any change of the master deck in the
  fight: the implanted Parasite, Lesson Learned's upgrade, Ritual Dagger's growth. ``obs_overflow`` is
  y''s (a deck of some 80 distinct groups would overflow the table; never seen out of combat). A
  fight whose snapshot deck is stale (below: ``deck_ok`` false) keeps y''s deck rows and deck_size.

No item touches the ``bags`` table (the next room's chances: bag 4's event conditions read HP, max
HP, gold and the deck's curses): it stays y''s, as under ``max_hp`` from the start. A later item
(relic counters) is one more entry of `RESET_ITEMS` with its snapshot fields (`_FIELDS`), the tables
`observe` reads for it (`_OBSERVES`) and its few lines in `ycirc`.

**The pre-fight snapshot** (`ExitSnapshots`, per env, numpy on the host): the reset items' fields of
**the last macro row before the fight** (``scalars.turn == 0`` and a kind of `search.MACRO_KINDS`,
`chains.classify`'s macro row; not the fight's first row, whose potions carry combat-time flags such
as ``can_use_now`` and whose card table holds the piles, not the deck). `observe` reads each env
step's new row from the ring (the tables `ExitSnapshots.observes`): an episode's start (the
step ``done``) invalidates the snapshot, a macro row takes it. A fight has no macro row, so the
snapshot stays frozen from the fight's first decision ``x0`` to its exit, through A20's double boss
(a kill straight into the next fight) too; it carries across windows (the tracker lives as long as
the env). An episode that starts in a fight (a row start) has none until its first macro row: such
an exit takes ``y° = y'`` (the term is exactly C) and is counted (``exit_no_snapshot``).

**The macro row's own action.** The snapshot is the macro row's observation, taken before its action;
when that action and the env's auto-steps after it (a lone Proceed, a forced map edge) lead straight
into the fight, whatever the action changed is in y' and not in the snapshot, so the term would charge
it to the fight: a card picked on the reward screen, a smith's upgrade, an event's curse, gold an event
gave, Maw Bank's 12 on entering the room (ts_lra's greedy A20 runs: a third of the exits had their
deck so moved, 8% their gold; tests/exit_reset_check.py). The ``gold`` and ``deck`` items therefore
also read **the fight's first decision** ``x0`` (the first row in combat after the snapshot's macro
row; ``pending`` per env): ``gold`` takes
x0's ``scalars.gold`` (no theft and no Hand of Greed before the player's first turn, so it is the
gold the fight started with), and ``deck`` checks its rows at x0 (``deck_ok``, `_deck_at_x0`): x0's
``deck_size`` must be the snapshot's and every card of the snapshot's deck (id, upgrades and the
bottled flag, with its count: a Bottled relic's pick moves the flag alone) must be among x0's card
rows (the piles hold the deck's combat copies, which carry the flag, and whatever the fight's
start adds beside them: Toolbox's or Enchiridion's card, Mark of Pain's Wounds). One case is repaired:
x0's deck one card larger, the snapshot's cards all there, and the cards beyond them holding exactly
one id and upgrade that the macro row showed in a card row of its own (a card reward's pick, a shop's
purchase as its last action): that row joins the snapshot's deck rows as a deck row, in the encoder's
order. In combat the card table holds the piles, not the deck rows, so any other stale deck (a smith's
upgrade: the campfire before a boss leads straight into the fight; an event's curse or transform; Warped
Tongs' upgrade of a hand card at x0, a false alarm) cannot be re-read: its fight keeps y''s deck (the
fight's own deck change is not priced there; on ts_lra's runs one exit in five, two thirds of them
after a deck grid, the smith's). A20's double boss has no macro row between its fights,
so its second fight's first decision changes nothing. The potions and max HP items (the default) keep
the macro row's values as before, and so the same blind spot (a potion claimed on the reward screen
just before a forced path into the fight is free to drink in it): changing them would move the
default.

**Exactly C when nothing changed.** Rows whose y° equals y' in every touched table are not passed
again: their ``W(y°)`` is ``W(y')`` itself, and the term is computed as ``C + (W(y') - W(y°))``, so it is
exactly C there (a fresh pass would differ by batch composition, ~1e-6).

**The constant alone** (``ppo.py --combat-exit const``; the user's decision of 2026-11-21,
docs/research/fresh-lineage-proposal.md "Settled", the exit term (A): "let's go with the constant alone. We will train potion
use in the offline portion"): the step that leaves a fight alive earns exactly ``C`` (``--combat-exit-const``) and nothing
else: no ``W(y')``, no y°, no snapshot tracker (`ExitSnapshots` is never built), no macro pass at the exits, in the trainer's
combat chain (the truncated step whose final row is out of combat alike) and in the search's combat lines (a line that left
its fight alive is valued by its rewards plus ``C``: `search.Lookahead`'s ``combat_exit="const"``). So V's target holds no W
and V prices a fight by its HP alone: a potion used, max HP or gold lost in a fight cost nothing in V's eyes (the offline
rounds teach potion use: the proposal). ``--combat-exit-reset`` is validated and not read. It needs ``--chains semi`` and
``--c-w`` 1.0 as ``const_diff`` does, and **refuses the combat charges** (`combat_charges.check_settings`: they move the W
difference ``W(y') - W(y°)`` from the exit to the actions, and this option removes that difference). Terminal steps as below.

**Terminal steps get no exit term**, as the old rule: killing the Heart is a VICTORY terminal (the
fight gets the run reward's +5 and its HP terms), a death bootstraps 0, a keyless Act 3 boss kill is
terminal (`chains.combat_chain`'s ``leave`` excludes ``done``; the search's ``live`` zeroes a
terminal's value).

The callers: the trainer's combat chain (`chains.combat_chain`'s ``exit_r``, built in ``ppo.py``,
and its truncated-step bootstrap), the search's combat lines (`search.Lookahead`'s ``combat_exit``;
under its ``combat_exit_w_net`` W is a separate network's win probability times a multiplier, the user's
decision of 2026-11-18: `search`'s module docs "The separate W in the combat exit term"; ``vfit fight
--combat-exit-w-net`` likewise), `critic_rows`' ``Gc`` (the policy's W always). Numpy only (torch is imported by `w_circ` alone), so the module imports
anywhere.
"""

from __future__ import annotations

import numpy as np

# `ppo.py --combat-exit`: w, the old ``c_w * W(y')``; const_diff, ``C + W(y') - W(y°)``; const, ``C`` alone (module docs "The
# constant alone").
COMBAT_EXITS = ("w", "const_diff", "const")
# `ppo.py --combat-exit-reset`'s items, in the order they apply (module docs).
RESET_ITEMS = ("potions", "max_hp", "gold", "deck")
DEFAULT_RESET = "potions,max_hp"
DEFAULT_CONST = 3.0

# The snapshot's fields per item (`ExitSnapshots.fields`; their shapes per env in `ExitSnapshots.__init__`).
_FIELDS = {
    "potions": ("potions", "pmask"),
    "max_hp": ("max_hp",),
    "gold": ("gold",),
    "deck": ("deck", "deck_b", "deck_size", "deck_ok"),
}
# The observation tables an item's y° rewrites, and the ones `ycirc` reads besides.
_TOUCHED = {
    "potions": ("potions", "mask", "options"),
    "max_hp": ("scalars",),
    "gold": ("scalars",),
    "deck": ("cards", "cards_b", "scalars"),
}
_READS = ("relics",)  # Sozu (the potion items' claimability)
_RULE_READS = ("scalars",)  # the env's discard rule (`WaitingPotionRule`): the decision kind and the gold
# The observation tables `ExitSnapshots.observe` reads of a ring row, per item (``scalars`` always).
_OBSERVES = {
    "potions": ("potions", "mask"),
    "max_hp": (),
    "gold": (),
    "deck": ("cards", "cards_b"),
}


def parse_reset(spec) -> tuple[str, ...]:
    """The reset items of ``--combat-exit-reset`` (a comma list or a sequence of names), validated
    against `RESET_ITEMS` and put in their order; a name twice is one."""
    names = [s.strip() for s in spec.split(",")] if isinstance(spec, str) else [str(s).strip() for s in spec]
    names = [s for s in names if s]
    bad = [s for s in names if s not in RESET_ITEMS]
    if bad:
        raise ValueError(f"--combat-exit-reset: unknown item(s) {bad}: the items are {', '.join(RESET_ITEMS)}")
    if not names:
        raise ValueError(f"--combat-exit-reset names no item (the items are {', '.join(RESET_ITEMS)})")
    return tuple(s for s in RESET_ITEMS if s in names)


def check_settings(combat_exit: str, const: float, reset, chains: str, c_w: float) -> tuple[str, ...]:
    """Refuses a combination the exit term does not define (``ppo.py`` and `search.Lookahead` alike;
    raises ValueError) and returns the parsed reset items."""
    if combat_exit not in COMBAT_EXITS:
        raise ValueError(f"combat_exit must be one of {', '.join(COMBAT_EXITS)}, not {combat_exit!r}")
    items = parse_reset(reset)
    if not np.isfinite(const):
        raise ValueError(f"combat_exit_const must be finite, not {const}")
    if combat_exit == "const_diff":
        if chains != "semi":
            raise ValueError(f"combat_exit const_diff prices the combat chain's exit with the macro critic W: it needs chains semi, not {chains}")
        if c_w != 1.0:
            raise ValueError(f"combat_exit const_diff has no c_W (the term is C + W(y') - W(y°)): c_w must be 1.0, not {c_w}")
    if combat_exit == "const":
        if chains != "semi":
            raise ValueError(f"combat_exit const pays the combat chain's exit the constant C: it needs chains semi (the one chain of "
                             f"step has no exit), not {chains}")
        if c_w != 1.0:
            raise ValueError(f"combat_exit const has no c_W (the term is C alone, no W): c_w must be 1.0, not {c_w}")
    return items


class WaitingPotionRule:
    """The env's discard rule on observation rows (``"sts": {"discard_only_for_waiting_potion": true}``; `sts::mod`'s
    docs "Discards only for a waiting potion"; module docs, the ``potions`` item): `apply` rewrites the DISCARD_POTION
    bits and the ``potions`` table's ``can_discard`` of rows a potion edit touched as the env lists them under the rule,
    each held slot's bit := every slot full and no Sozu and a potion waiting at the row (`waits`: out of combat the
    screens' potions, in combat a playable Alchemize, `alchemize_playable`). Numpy, on the row's own tables."""

    # Knowing Skull's potion ask: the OPTIONS label its button starts with (`ask_options`, J:events/city/KnowingSkull.java:76).
    KNOWING_SKULL_POTION_LABEL = 4
    # Alchemize's card id (the Silent's; J:cards/green/Alchemize.java's ID "Venomology").
    ALCHEMIZE = "Venomology"

    def __init__(self, schema):
        import sts_env
        from sts_env import layout as L

        vocab = sts_env.vocab_names()
        self.c_gold = schema.col("scalars", "gold")
        # The combat clause (`alchemize_playable`): the decision kind and the turn, the hand's card ids, the PLAY bits of each
        # hand row.
        self.c_kind, self.k_turn = schema.col("scalars", "decision_kind"), schema.code("decision_kind", "COMBAT_TURN")
        self.c_turn = schema.col("scalars", "turn")
        self.c_card = schema.col("cards", "card_id")
        self.alchemize = vocab["card"].index(self.ALCHEMIZE) + 1  # cards.card_id: the id + 1
        self.max_hand, self.tps = L.MAX_HAND, L.TARGETS_PER_SOURCE
        self.play = slice(L.PLAY_BASE, L.PLAY_BASE + L.MAX_HAND * L.TARGETS_PER_SOURCE)
        self.c_exists, self.c_pid, self.c_disc = (schema.col("potions", c) for c in ("slot_exists", "potion_id", "can_discard"))
        self.c_okind, self.c_content, self.c_p0, self.c_enabled = (schema.col("options", c) for c in ("kind", "content_id", "p0", "enabled"))
        self.c_relic = schema.col("relics", "relic_id")
        self.o_reward, self.o_shop_potion, self.o_event = (schema.code("option_kind", k) for k in ("REWARD", "SHOP_POTION", "EVENT"))
        self.rt_potion = vocab["reward_type"].index("POTION") + 1  # a REWARD row's content_id: the type's code + 1
        self.knowing_skull = vocab["event"].index("Knowing Skull") + 1  # an EVENT row's content_id: the event's id + 1
        self.sozu = vocab["relic"].index("Sozu") + 1
        self.disc = slice(L.DISCARD_POTION_BASE, L.DISCARD_POTION_BASE + L.MAX_POTIONS)

    def waits(self, scalars: np.ndarray, options: np.ndarray, cards: np.ndarray | None = None,
              mask: np.ndarray | None = None) -> np.ndarray:
        """Whether an obtainable potion waits at each row (bool ``[B]``; module docs): a REWARD row of the potion type, a
        SHOP_POTION row whose shown price the gold covers (a sold-out slot included: the approximation), Knowing Skull's
        potion ask enabled; in combat a playable Alchemize (`alchemize_playable`, which reads ``cards`` and ``mask`` at a
        COMBAT_TURN row)."""
        kind, content, p0 = options[..., self.c_okind], options[..., self.c_content], options[..., self.c_p0]
        reward = ((kind == self.o_reward) & (content == self.rt_potion)).any(-1)
        shop = ((kind == self.o_shop_potion) & (content != 0) & (p0 <= scalars[:, self.c_gold][:, None])).any(-1)
        skull = ((kind == self.o_event) & (content == self.knowing_skull) & (p0 == self.KNOWING_SKULL_POTION_LABEL)
                 & (options[..., self.c_enabled] != 0)).any(-1)
        return reward | shop | skull | self.alchemize_playable(scalars, cards, mask)

    def alchemize_playable(self, scalars: np.ndarray, cards: np.ndarray | None, mask: np.ndarray | None) -> np.ndarray:
        """The env's combat clause (`sts::mod`'s docs "Discards only for a waiting potion", since 2026-11-23;
        `StsGame::alchemize_playable`): a COMBAT_TURN row (in combat: ``scalars.turn`` above 0, as the env writes every
        combat decision; an edited row set out of combat is none) whose hand holds an Alchemize (`ALCHEMIZE`: its ``use``
        obtains a random potion, dropped at full slots, J:cards/green/Alchemize.java:32-34) that the row's mask plays (a
        PLAY bit of its hand row: the engine's legal set's). Bool ``[B]``. Such a row needs its ``cards`` and ``mask``
        (refused without: the clause would read nothing); every other row is False whatever they are."""
        turn = (scalars[:, self.c_kind] == self.k_turn) & (scalars[:, self.c_turn] > 0)
        if not turn.any():
            return turn
        if cards is None or mask is None:
            raise ValueError("the discard rule's combat clause (a playable Alchemize) reads a COMBAT_TURN row's hand and mask: "
                             "pass the rows' cards and mask")
        cards = np.asarray(cards)
        hand = cards[:, : self.max_hand, self.c_card] == self.alchemize  # [B, MAX_HAND]
        plays = (np.asarray(mask)[:, self.play] != 0).reshape(len(turn), self.max_hand, self.tps).any(-1)
        return turn & (hand & plays).any(-1)

    def apply(self, potions: np.ndarray, mask: np.ndarray, scalars: np.ndarray, options: np.ndarray, relics: np.ndarray,
              rows: np.ndarray | None = None, cards: np.ndarray | None = None) -> np.ndarray:
        """In place on ``potions`` and ``mask`` (``[B, ...]``), for the rows ``rows`` (bool ``[B]``; None: all): each slot's
        DISCARD bit and ``can_discard`` := the slot holds a potion, every slot of the belt holds one, no Sozu, and `waits`
        (its combat clause reads ``cards``, the rows' card tables, and the PLAY bits of ``mask``, which this leaves as they
        are; needed where a row is a COMBAT_TURN). Returns the bits written (``[B, slots]``, every row)."""
        exists, pid = potions[..., self.c_exists] != 0, potions[..., self.c_pid]
        full = ~(exists & (pid == 0)).any(-1)
        sozu = (relics[..., self.c_relic] == self.sozu).any(-1)
        bits = (pid != 0) & (full & ~sozu & self.waits(scalars, options, cards, mask))[:, None]
        sel = np.ones(len(bits), dtype=bool) if rows is None else np.asarray(rows, dtype=bool)
        mask[sel, self.disc] = bits[sel].astype(mask.dtype)
        potions[sel, :, self.c_disc] = bits[sel].astype(potions.dtype)
        return bits


class ExitSnapshots:
    """The pre-fight snapshot per env (module docs) for ``n`` envs of ``schema``: the reset items'
    fields of the last macro row, valid until the episode ends. ``history`` T > 0 keeps a copy per
    rollout step (`record`, `at`: the trainer's advantage stage reads the snapshot of each exit's
    step). ``macro_kinds``: the macro decision kinds' names (None: `search.MACRO_KINDS`, imported
    then: the search module imports torch). ``auto_potions``: the env claims reward potions
    (`rewards.auto_claims_potions` of its config; module docs, the ``potions`` item): `ycirc`
    puts the exit step's claims into y°'s free slots when given the last combat rows.
    ``discard_rule``: the env's discard rule (`rewards.discard_only_for_waiting_potion` of its
    config; module docs): `ycirc` recomputes the rewritten rows' DISCARD bits by it."""

    def __init__(self, schema, n: int, reset=DEFAULT_RESET, history: int = 0, macro_kinds=None, auto_potions: bool = False,
                 discard_rule: bool = False):
        import sts_env
        from sts_env import layout as L

        if macro_kinds is None:
            from .search import MACRO_KINDS as macro_kinds
        self.items = parse_reset(reset)
        self.n = int(n)
        names = schema.enums["decision_kind"]
        self.macro_kind = np.zeros(len(names), dtype=bool)
        self.macro_kind[[names.index(k) for k in macro_kinds if k in names]] = True
        sc = lambda c: schema.col("scalars", c)  # noqa: E731
        self.c_turn, self.c_kind, self.c_hp, self.c_max_hp = sc("turn"), sc("decision_kind"), sc("hp"), sc("max_hp")
        self.c_exists, self.c_pid = schema.col("potions", "slot_exists"), schema.col("potions", "potion_id")
        self.c_okind, self.c_content, self.c_enabled = (schema.col("options", c) for c in ("kind", "content_id", "enabled"))
        self.c_relic = schema.col("relics", "relic_id")
        self.c_gold, self.c_deck_size = sc("gold"), sc("deck_size")
        self.c_card, self.c_loc = schema.col("cards", "card_id"), schema.col("cards", "loc")
        self.loc_deck = schema.code("loc", "DECK")  # a deck group's row (`cards.loc`)
        # The piles at a fight's first decision: the deck's combat copies live here (and what the fight's start added
        # beside them); an offer row at x0 (Toolbox's OFFER_CHOICE) is no deck copy and never counts (the review's
        # finding: a smith's upgrade would otherwise read as kept when the offer shows the unupgraded card).
        self.loc_piles = np.array([schema.code("loc", n) for n in ("HAND", "DRAW", "DISCARD", "EXHAUST", "LIMBO", "SET_ASIDE", "SELECTED")])
        self.max_hand = L.MAX_HAND  # the hand's rows, empty out of combat
        self.o_reward = schema.code("option_kind", "REWARD")
        vocab = sts_env.vocab_names()
        self.rt_potion = vocab["reward_type"].index("POTION") + 1  # a REWARD row's content_id: the type's code + 1
        self.sozu = vocab["relic"].index("Sozu") + 1  # relics.relic_id: the id + 1 (0: no relic)
        self.pv = slice(L.USE_POTION_BASE, L.SELECT_CARD_BASE)  # the potion verbs' bits: use and discard
        # The reward-potion rule (module docs): a slot's potion verbs within ``pv``, its USE bits and its DISCARD bit.
        self.auto_potions = bool(auto_potions) and "potions" in self.items
        # The env's discard rule (module docs): y°'s DISCARD bits recomputed on the rewritten rows.
        self.discard_rule = bool(discard_rule) and "potions" in self.items
        self.rule = WaitingPotionRule(schema) if self.discard_rule else None
        self._slot_bits = [np.r_[s * L.TARGETS_PER_SOURCE + np.arange(L.TARGETS_PER_SOURCE), L.DISCARD_POTION_BASE - L.USE_POTION_BASE + s]
                           for s in range(L.MAX_POTIONS)]
        self.opt = slice(L.CHOOSE_OPTION_BASE, L.CHOOSE_OPTION_BASE + L.OPTION_ROWS)
        scalar = ((), np.dtype(schema["scalars"].dtype))
        shapes = {"potions": (tuple(schema["potions"].shape), np.dtype(schema["potions"].dtype)),
                  "pmask": ((self.pv.stop - self.pv.start,), np.dtype(schema["mask"].dtype)),
                  "max_hp": scalar, "gold": scalar, "deck_size": scalar, "deck_ok": ((), np.dtype(bool)),
                  # the macro row's deck rows (``loc`` DECK), packed to the front in their order, then zero rows
                  "deck": (tuple(schema["cards"].shape), np.dtype(schema["cards"].dtype)),
                  "deck_b": (tuple(schema["cards_b"].shape), np.dtype(schema["cards_b"].dtype))}
        self.fields = {f: np.zeros((self.n, *shapes[f][0]), dtype=shapes[f][1]) for it in self.items for f in _FIELDS[it]}
        self.valid = np.zeros(self.n, dtype=bool)
        self.touched = tuple(dict.fromkeys(t for it in self.items for t in _TOUCHED[it]))
        # The tables `ycirc` reads of a y' row (under the discard rule its ``scalars`` too, whatever the items).
        self.needs = tuple(dict.fromkeys(self.touched + _READS + (_RULE_READS if self.discard_rule else ())))
        # The tables `observe` reads of a ring row (what a caller handing it a partial ring passes).
        self.observes = tuple(dict.fromkeys(("scalars",) + tuple(t for it in self.items for t in _OBSERVES[it])))
        # The gold and deck items look at the fight's first decision too (`observe`): per env, whether
        # the snapshot's macro row was the env's last row so far (that decision not seen yet). None
        # without them: the default's tracker is the one of before, operation for operation.
        self.pending = np.zeros(self.n, dtype=bool) if {"gold", "deck"} & set(self.items) else None
        self.c_count, self.c_upg = schema.col("cards", "count"), schema.col("cards", "upgrades")
        # The deck item's repair at x0 (`_deck_at_x0`): the macro row's whole card table per env (its
        # offer rows: the card its action may add), and the columns a card row turns into a deck row by.
        if "deck" in self.items:
            self._m_cards = np.zeros((self.n, *schema["cards"].shape), dtype=np.dtype(schema["cards"].dtype))
            self._m_cards_b = np.zeros((self.n, *schema["cards_b"].shape), dtype=np.dtype(schema["cards_b"].dtype))
            self.c_pos, self.c_group, self.c_price = (schema.col("cards", c) for c in ("pos", "group", "price"))
            self.b_flags = [schema.col("cards_b", c) for c in ("eligible", "playable_now", "pos_known", "selected")]
            self.b_bottled = schema.col("cards_b", "bottled")
        self.hist = {f: np.zeros((int(history), *a.shape), dtype=a.dtype) for f, a in self.fields.items()} if history else None
        self.hist_valid = np.zeros((int(history), self.n), dtype=bool) if history else None

    def reset(self) -> None:
        """Every env without a snapshot (an env's reset: `observe` takes the first macro row)."""
        self.valid[:] = False
        if self.pending is not None:
            self.pending[:] = False

    def observe(self, ring: dict[str, np.ndarray], slot: int, done: np.ndarray) -> None:
        """The row of ring slot ``slot`` (each env's new decision after a step; ``done [n]`` bool:
        that step ended its episode, so the row starts the next): an episode's start drops the
        snapshot, a macro row takes it (module docs). Idempotent: observing a row twice changes
        nothing."""
        sc = ring["scalars"][slot]
        self.valid &= ~np.asarray(done, dtype=bool)
        if self.pending is not None:  # the fight's first decision x0 after the snapshot's macro row (module docs)
            self.pending &= ~np.asarray(done, dtype=bool)
            x0 = self.pending & (sc[:, self.c_turn] > 0)
            if x0.any():
                i0 = np.flatnonzero(x0)
                if "gold" in self.items:
                    self.fields["gold"][i0] = sc[i0, self.c_gold]
                if "deck" in self.items:
                    self.fields["deck_ok"][i0] = self._deck_at_x0(ring["cards"][slot][i0], ring["cards_b"][slot][i0],
                                                                  sc[i0, self.c_deck_size], i0)
                self.pending[i0] = False
        kind = np.clip(sc[:, self.c_kind], 0, len(self.macro_kind) - 1)
        macro = (sc[:, self.c_turn] == 0) & self.macro_kind[kind]
        if not macro.any():
            return
        idx = np.flatnonzero(macro)
        if "potions" in self.items:
            self.fields["potions"][idx] = ring["potions"][slot][idx]
            self.fields["pmask"][idx] = ring["mask"][slot][idx, self.pv]
        if "max_hp" in self.items:
            self.fields["max_hp"][idx] = sc[idx, self.c_max_hp]
        if "gold" in self.items:
            self.fields["gold"][idx] = sc[idx, self.c_gold]
        if "deck" in self.items:
            # The deck rows packed to the front (a stable sort keeps their order: the encoder's), then zero rows.
            ca, cb = ring["cards"][slot][idx], ring["cards_b"][slot][idx]
            deck = ca[..., self.c_loc] == self.loc_deck
            order = np.argsort(~deck, axis=1, kind="stable")
            keep = np.take_along_axis(deck, order, 1)[..., None]
            self.fields["deck"][idx] = np.where(keep, np.take_along_axis(ca, order[..., None], 1), 0)
            self.fields["deck_b"][idx] = np.where(keep, np.take_along_axis(cb, order[..., None], 1), 0)
            self.fields["deck_size"][idx] = sc[idx, self.c_deck_size]
            self.fields["deck_ok"][idx] = True
            self._m_cards[idx], self._m_cards_b[idx] = ca, cb
        if self.pending is not None:
            self.pending[idx] = True
        self.valid[idx] = True

    def _deck_at_x0(self, cards: np.ndarray, cards_b: np.ndarray, deck_size: np.ndarray, envs: np.ndarray) -> np.ndarray:
        """Whether the snapshot's deck rows of ``envs`` are the deck at the fight's first decision
        (``cards``, ``cards_b``, ``deck_size``: that row's; module docs "The macro row's own
        action"), repaired where they can be. A card is its id, upgrades and bottled flag (the
        combat copies carry the master card's: `makeStatEquivalentCopy`; a Bottled relic's pick
        moves nothing else). Kept when x0's ``deck_size`` is the snapshot's and every card of the
        snapshot's deck (with its count) is among x0's card rows in the piles (HAND, DRAW, DISCARD,
        EXHAUST, LIMBO, SET_ASIDE, SELECTED: the deck's combat copies, and whatever the fight's start
        added beside them; an offer row shown at x0, Toolbox's choice, is no deck copy and does not
        count). Repaired when x0's deck holds
        one card more, the snapshot's cards all among x0's, and the cards x0 holds beyond them
        include exactly one card that the macro row showed in a card row of its own
        (the card its action added: a card reward's pick, a shop's purchase): that row becomes a
        deck row (``loc`` DECK, ``pos`` -1, ``group``, ``price`` and the per-decision flags 0) merged
        into the snapshot's deck rows in the encoder's order (a group's key is its every public
        column but ``count``: the same key counts one more), ``deck_size`` one more. Stale (False)
        otherwise: an upgrade, a removal, a transform, a curse an event added."""
        def key(rows, rows_b):
            return list(zip(rows[:, self.c_card].tolist(), rows[:, self.c_upg].tolist(), rows_b[:, self.b_bottled].tolist()))

        def tally(rows, rows_b):
            out: dict = {}
            for k_, n_ in zip(key(rows, rows_b), rows[:, self.c_count].tolist()):
                out[k_] = out.get(k_, 0) + n_
            return out

        ok = np.zeros(len(envs), dtype=bool)
        for j, e in enumerate(envs):
            d, db = self.fields["deck"][e], self.fields["deck_b"][e]
            n_d = int((d[:, self.c_loc] == self.loc_deck).sum())
            x = (cards[j][:, self.c_card] != 0) & np.isin(cards[j][:, self.c_loc], self.loc_piles)  # the piles' rows alone
            have, need = tally(cards[j][x], cards_b[j][x]), tally(d[:n_d], db[:n_d])
            if any(have.get(k_, 0) < n_ for k_, n_ in need.items()):
                continue
            grow = int(deck_size[j]) - int(self.fields["deck_size"][e])
            if grow == 0:
                ok[j] = True
                continue
            m, mb = self._m_cards[e], self._m_cards_b[e]
            other = np.flatnonzero((m[:, self.c_card] != 0) & (m[:, self.c_loc] != self.loc_deck))
            cand = [r for r, k_ in zip(other.tolist(), key(m[other], mb[other])) if have.get(k_, 0) > need.get(k_, 0)]
            if grow != 1 or len(set(key(m[cand], mb[cand]))) != 1:
                continue
            row, row_b = m[cand[0]].copy(), mb[cand[0]].copy()
            row[self.c_loc], row[self.c_pos], row[self.c_group], row[self.c_price], row[self.c_count] = self.loc_deck, -1, 0, 0, 1
            row_b[self.b_flags] = 0
            self._merge_deck_row(e, n_d, row, row_b)
            self.fields["deck_size"][e] += 1
            ok[j] = True
        return ok

    def _merge_deck_row(self, e: int, n_d: int, row: np.ndarray, row_b: np.ndarray) -> None:
        """One more card into env ``e``'s snapshot deck rows (``n_d`` of them, packed): a group of the
        same key (every public column but ``count``) counts one more, else the row goes in at its
        place in the encoder's order (the key's lexicographic order: ``cards`` then ``cards_b``)."""
        d, db = self.fields["deck"][e], self.fields["deck_b"][e]

        def k_of(a, b):
            a = a.astype(np.int64).tolist()
            a[self.c_count] = 0
            return a + b.astype(np.int64).tolist()

        new = k_of(row, row_b)
        at = n_d
        for i in range(n_d):
            k_i = k_of(d[i], db[i])
            if k_i == new:
                d[i, self.c_count] += 1
                return
            if k_i > new:
                at = i
                break
        if n_d >= len(d):
            return  # the table is full (never out of combat): the row dropped, as the encoder drops it
        d[at + 1 : n_d + 1], db[at + 1 : n_d + 1] = d[at:n_d].copy(), db[at:n_d].copy()
        d[at], db[at] = row, row_b

    def record(self, t: int) -> None:
        """Keeps the snapshots as they stand at rollout step ``t`` (every env's row ``t`` observed):
        the snapshot of an exit at step ``t`` (`at`)."""
        for f, a in self.fields.items():
            self.hist[f][t] = a
        self.hist_valid[t] = self.valid

    def current(self, envs: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """The snapshots of ``envs`` now (the search's roots): ``(fields, valid)``, a row per entry."""
        return {f: a[envs] for f, a in self.fields.items()}, self.valid[envs]

    def at(self, t: np.ndarray, envs: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """The snapshots `record` kept at steps ``t`` of ``envs`` (row by row)."""
        return {f: a[t, envs] for f, a in self.hist.items()}, self.hist_valid[t, envs]

    def ycirc(self, rows: dict[str, np.ndarray], snap: dict[str, np.ndarray], has: np.ndarray,
              before: np.ndarray | None = None) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """y° of ``B`` y' rows (module docs): ``rows`` holds at least the tables `needs` (``[B, ...]``
        each), ``snap`` and ``has`` the rows' snapshots and whether they have one (a row without is
        left as it is: ``y° = y'``). ``before``: the ``potions`` tables of the rows' last combat rows
        (``[B, ...]``; the rows the exit steps left), read only under ``auto_potions`` (module docs:
        the exit step's claims into y°'s free slots); None: the y° of before. Returns the rewritten
        tables `touched` (new arrays) and which rows differ from y' in any of them."""
        has = np.asarray(has, dtype=bool)
        B = len(has)
        out = {k: np.array(rows[k], copy=True) for k in self.touched}
        if "potions" in self.items:
            po, m, op = out["potions"], out["mask"], out["options"]
            po[has] = snap["potions"][has]
            m[has, self.pv] = snap["pmask"][has]
            if self.auto_potions and before is not None:
                self._claims_into(po, m, rows, np.asarray(before), has)
            free = ((po[..., self.c_exists] != 0) & (po[..., self.c_pid] == 0)).any(-1)
            free |= (np.asarray(rows["relics"])[..., self.c_relic] == self.sozu).any(-1)
            pot = (op[..., self.c_okind] == self.o_reward) & (op[..., self.c_content] == self.rt_potion) & has[:, None]
            op[..., self.c_enabled] = np.where(pot, free[:, None].astype(op.dtype), op[..., self.c_enabled])
            bits = (op[..., self.c_enabled] != 0) & (op[..., self.c_okind] != 0)
            m[:, self.opt] = np.where(pot, bits.astype(m.dtype), m[:, self.opt])
            if self.rule is not None:  # the env's discard rule on the rewritten rows (module docs)
                self.rule.apply(po, m, np.asarray(rows["scalars"]), op, np.asarray(rows["relics"]), has, cards=rows.get("cards"))
        if "max_hp" in self.items:
            sc = out["scalars"]
            mh = snap["max_hp"][has].astype(sc.dtype)
            sc[has, self.c_max_hp] = mh
            sc[has, self.c_hp] = np.minimum(sc[has, self.c_hp], mh)
        if "gold" in self.items:
            out["scalars"][has, self.c_gold] = snap["gold"][has]
        if "deck" in self.items:
            self._deck_rows(out, snap, has & np.asarray(snap["deck_ok"], dtype=bool))
        changed = np.zeros(B, dtype=bool)
        for k in self.touched:
            changed |= (out[k] != np.asarray(rows[k])).reshape(B, -1).any(1)
        return out, changed

    def _claims_into(self, po: np.ndarray, m: np.ndarray, rows: dict[str, np.ndarray], before: np.ndarray, has: np.ndarray) -> None:
        """`ycirc`'s reward-potion rule (module docs) on y°'s ``po`` and ``m`` (the snapshot's potions and potion bits
        already in): the potions the exit step gained (a slot of y' holding a potion other than ``before``'s in that slot:
        slots never shift) into y°'s free slots, both in slot order, as many as fit, each with its ``potions`` row and its
        potion verbs' bits from y'."""
        y, ym = np.asarray(rows["potions"]), np.asarray(rows["mask"])
        yid = y[..., self.c_pid]
        gained = (yid != 0) & (yid != before[..., self.c_pid]) & has[:, None]
        for b in np.flatnonzero(gained.any(1)):
            free = np.flatnonzero((po[b, :, self.c_exists] != 0) & (po[b, :, self.c_pid] == 0))
            for f, g in zip(free.tolist(), np.flatnonzero(gained[b]).tolist()):
                po[b, f] = y[b, g]
                m[b, self.pv][self._slot_bits[f]] = ym[b, self.pv][self._slot_bits[g]]

    def _deck_rows(self, out: dict[str, np.ndarray], snap: dict[str, np.ndarray], has: np.ndarray) -> None:
        """`ycirc`'s deck item on ``out``'s ``cards``, ``cards_b`` and ``scalars`` (copies of the y'
        rows; module docs): each row with a snapshot gets the snapshot's deck rows from the position
        of its own first deck row (with none, right after its last written row, past the hand's rows),
        its own deck rows cleared, every other row where it was; ``deck_size`` the snapshot's. Out of
        combat the encoder writes the deck groups last (``encode``'s section 3), so a y' row with a
        snapshot whose deck rows are not its last written rows is refused (ValueError)."""
        ca, cb, sc = out["cards"], out["cards_b"], out["scalars"]
        R = ca.shape[1]
        deck = ca[..., self.c_loc] == self.loc_deck  # [B, R]: y''s deck rows
        used = ca[..., self.c_card] != 0  # the rows written (an empty row is all zeros)
        last = np.where(used.any(1), R - np.argmax(used[:, ::-1], 1), 0)  # one past the last written row
        first = np.where(deck.any(1), np.argmax(deck, 1), np.maximum(self.max_hand, last))
        pos = np.arange(R)
        bad = has & ((pos[None, :] >= first[:, None]) & used & ~deck).any(1)
        if bad.any():
            raise ValueError(f"y' rows {np.flatnonzero(bad).tolist()} hold a card row after their first deck row (the "
                             "encoder writes the deck groups last out of combat): no y° for the deck item")
        n_s = (snap["deck"][..., self.c_loc] == self.loc_deck).sum(1)  # the snapshot's deck rows
        src = pos[None, :] - first[:, None]
        put = has[:, None] & (src >= 0) & (src < n_s[:, None])  # [B, R]: a snapshot row lands here
        clear = (has[:, None] & deck & ~put)[..., None]  # y''s deck rows the snapshot's do not cover
        at = np.clip(src, 0, R - 1)[..., None]
        out["cards"] = np.where(put[..., None], np.take_along_axis(snap["deck"], at, 1), np.where(clear, 0, ca)).astype(ca.dtype)
        out["cards_b"] = np.where(put[..., None], np.take_along_axis(snap["deck_b"], at, 1), np.where(clear, 0, cb)).astype(cb.dtype)
        sc[has, self.c_deck_size] = snap["deck_size"][has]


def w_circ(agent, snaps: ExitSnapshots, rows: dict[str, np.ndarray], snap: dict[str, np.ndarray], has: np.ndarray,
           obs: dict, wy, before: np.ndarray | None = None):
    """``W(y°)`` of ``B`` exits (torch; the trainer's advantage stage and `critic_rows`): ``rows`` the
    y' rows' tables on the host (`ExitSnapshots.needs` at least), ``snap``/``has`` their snapshots,
    ``obs`` the same rows' agent tables on the device, ``wy`` their ``W(y')`` ``[B]`` (the routed value
    at a row out of combat). The rows whose y° differs go through one ``stack="macro"`` pass with the
    rewritten tables; the others keep ``W(y')`` exactly (module docs). Returns ``(W(y°) [B] float32 on
    the device, changed [B] numpy bool)``. ``before``: the rows' last combat rows' ``potions`` (`ExitSnapshots.ycirc`)."""
    import torch

    mod, changed = snaps.ycirc(rows, snap, has, before)
    wc = wy.detach().float().clone()
    if changed.any():
        sel = np.flatnonzero(changed)
        sel_t = torch.from_numpy(sel).to(wc.device)
        o = {k: (torch.from_numpy(np.ascontiguousarray(mod[k][sel])).to(wc.device) if k in mod else v.index_select(0, sel_t))
             for k, v in obs.items()}
        wc[sel_t] = agent(o, stack="macro")[1].float()
    return wc, changed


__all__ = ["COMBAT_EXITS", "DEFAULT_CONST", "DEFAULT_RESET", "ExitSnapshots", "RESET_ITEMS", "WaitingPotionRule", "check_settings",
           "parse_reset", "w_circ"]
