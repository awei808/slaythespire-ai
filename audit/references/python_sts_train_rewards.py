"""Rewards, computed in Python from the ``events`` columns (DESIGN §7.7, Decision Log #22).

``events[t+1]`` holds the deltas of the transition taken from ``obs[t]``, accumulated over every
pass and auto-step; absolute stats never feed rewards directly.

- `CombatReward` is the combat reward agreed on 2026-10-01 (notes/design.md "Training defaults"):
  the net HP change per decision, a win bonus ``B`` and a small progress credit ``p`` that gives
  losing episodes a direction. It needs one number of per-env state besides ``events``.
- `ActReward` is the act reward of M3 (notes/archive/m3.review.md item 4; ``--reward act``): the same HP
  accounting over a whole act, the progress credit spread over the act's floors, and the win
  bonus at the act's end. It keeps the per-env state protocol of `CombatReward` (unused).
- `RunReward` is the run reward of M5 (the M5 plan's §1 item 1, decided by the user 2026-10-06;
  ``--reward run``): the act reward over the whole run, ``B`` at the run's VICTORY only, with an
  optional bonus ``--act-bonus`` at each act crossing (default 0). In heart runs (the episodes
  play the final act, ``"sts": {"final_act": true}``; the user's decision of 2026-10-07) ``B`` is
  paid only for killing the Heart (`plays_final_act`, ``RunReward(heart=True)``).
- **The macro reward** (track C2 of docs/research/2026-10-09-two-stacks-design.md, §2.1;
  ``ppo.py --chains semi``) is the run (or act) reward **without its HP term**: ``hp_term=False`` on
  `ActReward` and `RunReward` (`make_rule(..., hp_term=False)`, ``Rewarder(..., hp_term=False)``),
  so ``r^M_t = p_floor * floor_delta + B * (the Heart died at the step; in heart runs, else
  victory) + b * crossed``. One definition of the floor and win terms serves both rewards: the
  flag only leaves the HP term out, and with it on the arithmetic is the one of before, operation
  for operation. The free-kill penalty and the turn cost are the trainer's and the search's own
  terms on combat rows; neither reaches the macro chain. The per-env state protocol is kept
  (unused), numpy and torch alike.
- **The macro HP shaping knob** (track H, 2026-10-09; ``ppo.py --macro-hp-scale S``): ``hp_term``
  is a **scale**, not only a switch (`hp_term_scale`): ``True`` is the rule's own ``hp_scale`` (the
  run and act rewards of before), ``False`` or 0 no HP term (the macro reward above), and a number
  ``S > 0`` the term ``(HP healed - HP lost) / S`` on every step, combat steps included, in the
  same operation order as the run reward's own term (so ``hp_term=80`` *is* the run reward, bit
  for bit, and ``hp_term=0`` the macro reward of before). At gamma 1 the term telescopes to
  ``(HP_end - HP_start) / S`` with HP 0 at a death: potential-based shaping, which leaves the
  optimal policy where it was and gives the macro critic an explicit HP signal in place of the
  sparse one it would otherwise get from downstream deaths alone. The combat and events modes take
  ``hp_term=True`` alone.
- **The floor refund** (the user's decision, 2026-10-19; ``ppo.py --floor-refund``, default 1;
  notes/design.md "The floor refund (2026-10-19)"; ``floor_refund`` on `ActReward`, `RunReward`,
  `make_rule` and `Rewarder`, off there by default): the act and run rewards (the macro reward
  too) pay back the floor credit at every terminal step that pays no ``B`` (a death, a STALLED
  end, a cap's end where it is a terminal, a heart run's keyless Act-3 VICTORY): ``reward -=
  p_floor * floor_end``, ``floor_end`` the run's **absolute** floor counter at the end
  (``ep_stats.floor``), not the credit the episode collected. That is the potential ``Phi(s) =
  p_floor * floor(s)``: at gamma 1 the return still to come from a state ``s`` is ``(B + p_floor *
  f_win) * P(win | s) - p_floor * floor(s)`` (HP and act-bonus terms apart), which depends on the
  floor the observation shows, not on the floor where the episode started (an episode whose first
  observation is on floor ``k`` nets ``-p_floor * k`` from its floors when lost, 0 from Neow), and
  the objective is proportional to the win probability (at ``--act-bonus`` 0, the default: a lost
  run keeps ``b`` per crossing): without the refund it was ``B * P(win) +
  p_floor * E[floors]``, which pays a lost run for surviving longer. A win keeps its credit. The
  caller says which steps are terminal (``terminal``: the env's terminated flag, and a cap's cut
  under ``--cap-terminal``; a truncation bootstraps and gets nothing); the floor is read from the
  step's ``ep_stats`` (written at every done step: the same counter ``scalars.floor`` shows and
  ``floor_delta`` differences, so the credits telescope into it exactly: every floor change after
  an episode's first observation, the exam's swap and an act transition's included, is one step's
  ``floor_delta``), because the terminal step's observation is already the next episode's.
  **Which chain pays it** (the user's decision, 2026-10-19: take back the credit where it was
  paid): the one chain of ``--chains step``; under ``semi`` the macro chain (a death inside a
  fight ends its transition from the last node and pays it there) and the combat chain only under
  the exit ``w`` (`combat_refund`). The trainer's own rules compute the task reward without it
  (``charts/episodic_return`` stays comparable across the switch) and it applies the refund per
  chain from one tensor (`ActReward.loss_refund`); the search's and the bridge's rules carry it
  (``floor_refund``: the macro lines' rule always, the combat waves' as `combat_refund` says).
- **The annealed elite bonus** (the user's decision, 2026-10-19; ``ppo.py --elite-bonus B
  --elite-bonus-anneal-steps N``, default 0: off; notes/design.md "The annealed elite bonus (2026-10-19)"): an
  exploration bonus ``b`` paid at every step that wins an elite fight of Acts 1-3 (`elite_bonus_wins`: ``events.elite_won``,
  written at a won fight in a ``MonsterRoomElite``, the burning elite's included; never in an event's fight, a ``?``'s
  or a boss's; Act 4's one elite cannot be avoided and pays none), ``b`` annealed linearly from ``B`` to 0 over the run's
  first ``N`` env steps (`elite_bonus_at`; ``N`` 0: constant). **The macro chain's alone** under ``--chains semi`` (the
  routing is what it is meant to move; V's combat chain never sees it), the one chain under ``step``. Not
  potential-based on purpose (it is meant to change the policy while it lasts, then vanish: the final objective is the
  Heart's alone) and not refunded at a loss (independent of the floor refund). Not in the task reward
  (``charts/episodic_return``), the evaluation, the value report or the bridge: a training signal, as the free-kill
  penalty. The trainer applies it per chain from one tensor, the search's lines as the trainer's chains
  (`search.Lookahead.set_elite_bonus`). **Under semi it needs the exit ``const_diff``** (`elite_bonus_exit_refusal`):
  ``C + W(y') - W(y°)`` prices two post-fight states (``y°`` is ``y'`` with the reset items set back), so this elite's ``b``
  (paid in W's transition through the fight) is in neither and the later elites' cancel, leaving V's survive-or-die gap
  ``C``; only a second-order term reaches V, W's prices of the reset items (and the hallway charges' W prices) carrying ``b``
  times the item's effect on the elite wins ahead, bounded and fading with the anneal (accepted). The exit ``w`` (``c_w *
  W(y')``) would carry ``b`` times the elite wins ahead into V: refused. Refused with the Act-2 exam too (its fight is an
  elite room every act episode ends in).
- **The annealed hallway potion tax** (the user's decision, 2026-10-19; ``ppo.py --hallway-potion-tax T
  --hallway-potion-tax-anneal-steps N``, default 0: off; notes/design.md "The annealed hallway potion tax (2026-10-19)";
  research.ideas.md "2026-10-19 The potion loop and D3"): ``-t`` at every env step whose **player's own action** uses or
  discards a potion (`potion_actions`: the USE_POTION and DISCARD_POTION verbs) at a decision of a **hallway fight** (the
  combat charges' room rule: the fight's segment's first decision has ``scalars.room_kind`` MONSTER; `HallwayFights` follows
  it per env on the host), ``t`` annealed linearly from ``T`` to 0 over the run's first ``N`` env steps (`potion_tax_at`, the
  elite bonus's schedule). Never at an elite's, a boss's or an event's fight, nor for what the player did not choose (the
  Fairy in a Bottle's use at a death, a potion gained or drunk by a card). **Why** (measured, research.ideas.md): the main
  line's fighter spends potions in hallway fights, so W prices them low (calibrated to that habit), so the run leaves reward
  potions and reaches its bosses without them, where one is worth 1.5-3.6 Heart points; play-time bans lose (the fighter is
  co-adapted) and the combat charges are circular (they true up to W's own price). An **exogenous** price, not trued up: the
  fighter learns hallways without potions while it lasts, and W sees potion-rich bosses. **The combat chain's** under
  ``--chains semi`` (the drink is a combat decision: V's ``r``; W's chain never sees it), the one chain under ``step``; the
  search's combat lines as those chains (`search.Lookahead.set_potion_tax`). **Not trued up at the exit and not refunded at
  a death** (unlike the charges): it is a temporary change of the objective, not a price of the potion, so a hallway drink
  costs ``t`` whatever follows; a drink that prevents a death still pays far less than the death costs (a lost run). Not in
  the task reward (``charts/episodic_return``), the evaluation, the value report or the bridge: a training signal, as the
  free-kill penalty.
- **The annealed key and boss bonuses** (the user's decision, 2026-10-19; ``ppo.py --key-bonus K --key-bonus-anneal-steps N``
  and ``--boss-bonus "b1,b2,b3" --boss-bonus-anneal-steps N``, default 0: off; notes/design.md "The annealed key and boss
  bonuses (2026-10-19)"): two milestone bonuses in the macro chain, the elite bonus's model (its schedule, chains, restart rule
  and refusals), for the reward cliff between Act 2 and the Heart (line ry: Act 1 0.97, Act 2 0.49, Act 3 0.07 and the keys
  almost never). **The key bonus** pays ``k_key`` at the step that obtains a key: ruby (the campfire's Recall), emerald (the
  burning elite's EMERALD_KEY reward), sapphire (a chest's SAPPHIRE_KEY reward, taken instead of its relic). The env writes no
  key event, so `key_gains` reads the observation's key scalars (``ruby_key``, ``emerald_key``, ``sapphire_key``, schema 1.16:
  ``Settings.hasRubyKey`` and the others) changing 0 -> 1 between a step's decision and the next row of the same episode (a
  step that ends the episode pays nothing: its next row is the next episode's; only a cap's cut can end one at a key's step).
  One value for the three keys or one each (`parse_bonus_triple`: ``"K"`` or ``"r,e,s"``). Needs the final act (no key exists
  without it). **The boss bonus** pays ``b_act`` at every step that wins a boss fight of Acts 1-3 (`boss_bonus_wins`:
  ``events.boss_won``, a ``MonsterRoomBoss``'s won fight; the act the step's decision's ``scalars.act``): **each of A20's two
  Act-3 bosses pays ``b3``** (the env writes ``boss_won`` at both), the Heart (Act 4) none (it pays ``B``), never an event's
  fight (Mind Bloom's boss: the room stays an ``EventRoom``). Both anneal linearly over the run's env steps as the elite bonus
  (`key_bonus_at`, `boss_bonus_at`: every value of a triple by the same factor), are the macro chain's alone under ``--chains
  semi`` and the one chain's under ``step``, are not refunded at a loss and never in the task reward, the evaluation, the value
  report or the bridge. **Under semi they need the exit ``const_diff``** (`milestone_exit_refusal`): ``c_w * W(y')`` would
  carry the keys and bosses still ahead into V, the elite bonus's argument; under ``const_diff`` both of the exit's states are
  post-fight, so V sees only W's prices of the reset items (second order, fading with the anneal). The Act-2 exam is allowed
  for both: the exam's fight is an elite room (no ``boss_won``, no key), and every act's boss is unavoidable anyway, so the
  boss bonus is a milestone on the way to the win, not a routing lure.
- **The key forfeit and its penalty** (the user's decision, 2026-10-20; notes/design.md "The key forfeit (2026-10-20)"):
  the env's ``"sts": {"key_forfeit": true}`` (schema 1.25, training only) ends a heart run at the step after which the three
  keys can no longer all be held before the Act-3 boss, outcome ``FORFEIT`` (terminated, ``ep_stats.win`` 0, the keys in
  ``ep_stats.forfeit_keys``: `FORFEIT_KEY_BITS`). Every rule reads it as any terminal loss: no ``B``, and the floor refund
  pays there when on (``terminal``, no ``B``). **The forfeit penalty** (``ppo.py --forfeit-penalty hp|C|0``, default 0: none;
  `ForfeitPenalty`, ``forfeit_penalty`` on `ActReward`, `RunReward`, `make_rule` and `Rewarder`, off there by default): a
  FORFEIT step also pays ``-ep_stats.hp / hp_scale`` (``hp``: what a death would cost in HP, the HP the run still held) or
  ``-C`` (a constant). **The macro chain's** under ``--chains semi`` (W's ``rm``; a forfeit on a combat row, a Smoke Bomb out
  of the burning elite, ends the macro transition from its last node there, as a death's refund), the one chain's under
  ``step``; never V's under semi. The trainer's rules compute the task reward without it and the trainer applies one tensor
  per chain (`ForfeitPenalty.__call__`), the search's lines through their rules' own ``forfeit_penalty`` (the macro lines'
  rule under semi, every wave's under step). Never in ``charts/episodic_return``, the evaluation (which never sets the env's
  flag), the value report or the bridge: a training signal.
- **The HP scale per class** (the multi-character plumbing, 2026-11-23; a default the user may veto:
  docs/research/2026-11-22-multichar/evidence/mc-plumb-values.md): the HP term's divisor ``hp_scale`` (the combat, act and
  run rewards', the forfeit penalty's ``hp``) is **the class's starting max HP** (`CHARACTER_MAX_HP`, the engine's
  ``CharacterDef::max_hp``: the Ironclad 80, the Silent 70, the Defect 75, the Watcher 72), so losing a class's whole
  starting HP costs 1 for every class, as the Ironclad's 80 did. The class is the env config's (`env_character`:
  ``"sts": {"character": ...}``, absent: the Ironclad), the scale `hp_scale_of` it; every rule a run, its evaluation and its
  search build passes it (``hp_scale`` on `make_rule` and `Rewarder`; the search reads its env's config, as it reads
  ``heart``). **The Ironclad's scale is the constant 80.0 of before**, so its rewards do not move by a bit; the rules' own
  default stays 80.0. A file sampler's rows may each play their own spec's class while the config names none: every row is
  then scaled as the Ironclad (a per-row scale would read ``scalars.character``; no run mixes classes yet). The ``events``
  mode's default weights (``hp_lost`` -1/80) are not a class's: ``--rewards`` gives them.
- The older form is a plain dot product ``events @ w`` with weights named by event column
  (`weights_array` in numpy, `weight_vector` its torch twin): ``--reward events``.
"""

from __future__ import annotations

import numpy as np

from sts_env import Schema
from sts_env.layout import (CHOOSE_OPTION_BASE, CONFIRM, DISCARD_POTION_BASE, END_TURN, FREE_KILL_END_TURN_EXEMPT,
                            FREE_KILL_WORD_BITS, PLAY_BASE, SELECT_CARD_BASE, USE_POTION_BASE)

# §0 (d): the starting reward is -HP lost, plus a win bonus. HP is scaled to O(1) per combat:
# losing the Ironclad's whole 80 HP costs 1, as much as the win is worth. (The toy game, with
# 40 HP, used -1/40.)
DEFAULT_WEIGHTS: dict[str, float] = {
    "hp_lost": -1.0 / 80.0,
    "combat_won": 1.0,
}

# The one switch for what "the act is won" means to `ActReward` (m3.review item 4): the step
# whose `events.victory` is 1. Track G2's act episodes end ACT_END after the boss relic screen and
# write `victory` there (plan: "the env scores it as the win"). Until the env writes `victory`
# in act episodes, `boss_won` (1 at the won combat in the act's boss room) is the fallback: the
# two differ only in which step pays B (nothing after the kill changes HP), never in the total.
ACT_WON_EVENT = "victory"

# The floors one act climbs, over which the act reward spreads its progress credit: from Neow
# (floor 0) past the boss (floor 16 in the engine's own counter; notes/design.md "Combat loadout
# sampler") into the boss's treasure room (floor 17), where the act ends (ACT_END;
# docs/contracts/protocol.md). So a whole act pays p (review finding A7: 16 paid 17p/16).
ACT_FLOORS = 17

REWARD_MODES = ("combat", "act", "run", "events")

# The HP scale per class (module docs "The HP scale per class"): each class's starting max HP by its config name (``"sts":
# {"character": ...}``, `sts_env`'s names), the engine's ``CharacterDef::max_hp`` (crates/sts-generated/src/characters.rs,
# generated from each class's CharSelectInfo in the jar), before the ascension's loss (A14). tests/test_rewards.py checks
# each against the max HP a Neow start at A0 embarks with.
CHARACTER_MAX_HP = {"ironclad": 80, "silent": 70, "defect": 75, "watcher": 72}
DEFAULT_CHARACTER = "ironclad"


def env_character(config: dict | None) -> str:
    """The class an env config's episodes play (``"sts": {"character": ...}``, `sts_env.VecEnv`'s docs; absent or None, no
    config or another game: ``"ironclad"``): `sts_train.character.of_config`, the one reader of the key (the run's character
    rule). A name the env does not know is refused here as the env refuses it (ValueError)."""
    from .character import of_config

    if not config:
        return DEFAULT_CHARACTER
    try:
        name = of_config(config)
    except SystemExit as e:  # (the rule's refusal of an unknown name, as this function's callers expect it)
        raise ValueError(str(e)) from None
    return name or DEFAULT_CHARACTER  # (None: another game's config)


def hp_scale_of(config: dict | None) -> float:
    """The reward's HP scale of an env config's episodes (module docs "The HP scale per class"): its class's starting max
    HP, `CharacterDef::max_hp` (`CHARACTER_MAX_HP`), as a float; 80.0 for the Ironclad (no ``character``: every config of
    before), the rules' default."""
    return float(CHARACTER_MAX_HP[env_character(config)])

# The win bonus ``B`` when ``--win-bonus`` is not given (notes/archive/m3.review.md item 4): 3 for a
# combat; 5 for an act, whose objective is nearly pure win probability (at A0-A4 the game heals to
# full after the Act-1 boss, so the HP carried out of the act is worth little); 5 for a run (the
# M5 plan's §1 item 1, decided by the user 2026-10-06), paid at the run's VICTORY alone. Raising
# the run's B toward infinity (winning is what matters) is a planned experiment, with its control.
WIN_BONUS = {"combat": 3.0, "act": 5.0, "run": 5.0}

# The modes whose episodes play out of combat (act and run episodes): the per-kind defaults, the
# out-of-combat tables and ``--cap-terminal 1`` follow them (`ppo.resolve_defaults`).
PLAYS_ON = ("act", "run")


def plays_final_act(config: dict | None) -> bool:
    """Whether an env config's episodes play the final act (``"sts": {"final_act": ...}``, schema
    1.16: the key hooks of Acts 1-3, and a run holding the three keys plays on into Act 4): heart
    runs, whose run reward pays ``B`` only for killing the Heart (`RunReward`'s ``heart``). A config
    that leaves ``final_act`` out gets the env's default (``sts_env.VecEnv``'s docs; track
    HEART-ROWS): on for act and run episodes, off for combat episodes. (The trainer and the
    evaluation write the flag into every act and run config they play, so a checkpoint's config
    from before the default, which leaves it out, is read as off there: `eval.played_final_act`.)"""
    if not config or config.get("game", "sts") != "sts":
        return False
    sts = config.get("sts") or {}
    if "final_act" in sts:
        return bool(sts["final_act"])
    return sts.get("episode", "combat") in ("act", "run")


def default_win_bonus(mode: str) -> float:
    """`WIN_BONUS` of a reward mode (``events`` has no bonus of its own: the combat value)."""
    return WIN_BONUS.get(mode, WIN_BONUS["combat"])


# The free-kill rule (notes/design.md "The free-kill rule"; the export behind ``"sts":
# {"free_kill": true}``): ``scalars`` 53-56 (schema 1.17), three packed PLAY-slot words and the
# flags (`sts_env.layout.free_kill_mask`), then 57-59 (schema 1.18), the plays the counter relics
# exempt from the penalty, packed the same way. The trainer's penalty (``ppo.py --free-kill-penalty``), its
# root term in the search (`search.Lookahead`'s ``free_kill_penalty``) and the evaluation's
# missed-free-kill metric (`eval.free_kill_summary`) all read `free_kill_misses`.
FREE_KILL_COLUMNS = ("free_kill_plays_0", "free_kill_plays_1", "free_kill_plays_2", "free_kill_flags",
                     "free_kill_exempt_0", "free_kill_exempt_1", "free_kill_exempt_2")


def free_kill_on(config: dict | None) -> bool:
    """Whether ``config`` plays with the env's free-kill export on (``"sts": {"free_kill": true}``)."""
    return bool(config) and config.get("game", "sts") == "sts" and bool((config.get("sts") or {}).get("free_kill"))


def _free_kill_parts(fk, actions):
    """``(has, play, outside, exempt, end)`` of `free_kill_misses` (its docs)."""
    w0, w1, w2, flags = fk[..., 0], fk[..., 1], fk[..., 2], fk[..., 3]
    has = (w0 != 0) | (w1 != 0) | (w2 != 0)
    play = (actions >= PLAY_BASE) & (actions < USE_POTION_BASE)
    k = (actions - PLAY_BASE) * play  # 0 where not a play: any word, masked below
    word = k // FREE_KILL_WORD_BITS
    bit = k % FREE_KILL_WORD_BITS
    w = w0 * (word == 0) + w1 * (word == 1) + w2 * (word == 2)
    outside = ((w >> bit) & 1) == 0
    if fk.shape[-1] >= 7:  # schema 1.18: the counter relics' exempt plays
        x = fk[..., 4] * (word == 0) + fk[..., 5] * (word == 1) + fk[..., 6] * (word == 2)
        exempt = ((x >> bit) & 1) != 0
    else:
        exempt = play & False
    end = (actions == END_TURN) & ((flags & FREE_KILL_END_TURN_EXEMPT) == 0)
    return has, play, outside, exempt, end


def free_kill_misses(fk, actions):
    """Which ``actions`` pass up a free kill: at a decision whose free-kill set is non-empty (the
    rule on), a card play outside the set that the counter relics do not exempt (schema 1.18), or
    END TURN without the exemption bit; potion actions (and every other action, and every decision
    without a free kill) never do. ``fk`` holds the export words of each decision (``scalars[...,
    53:60]``, integers: the three packed PLAY words, the flags, the three packed exempt words; the
    first four alone read as no exemption), ``actions`` the action indices, broadcastable against
    ``fk[..., 0]`` (``[N]`` for one per decision, ``[N, 256]`` for every action of each). Returns
    booleans of the broadcast shape. Integer and comparison operators only, so numpy arrays and
    torch tensors (int64 both) take the same code: the penalty, the search's root term and the
    metric are one definition."""
    has, play, outside, exempt, end = _free_kill_parts(fk, actions)
    return has & ((play & outside & ~exempt) | end)


def free_kill_exempted(fk, actions):
    """Which ``actions`` the counter relics exempt (`free_kill_misses`' docs): a card play outside
    a non-empty set that would miss but for its exempt bit. The metric counts them apart."""
    has, play, outside, exempt, _ = _free_kill_parts(fk, actions)
    return has & play & outside & exempt


def turns_passed(turn_now, turn_next, done):
    """The player turns a step passed in combat (``ppo.py --combat-turn-cost``, track FK-3c): the
    next decision's turn number (``scalars.turn``) above the step's own, both in combat (turn 1 and
    up; 0 is out of combat), the episode going on (``done`` false: after an end the next row is
    another episode's). A turn ended by END TURN or otherwise (Time Warp; the env's auto chain
    through a single-legal END TURN counts each turn) is charged at the next turn's first decision;
    a step that ends the combat (a kill, a death, a cap) charges nothing, nor does entering one.
    numpy arrays and torch tensors alike (integer and comparison operators only)."""
    inc = turn_next - turn_now
    return inc * ((inc > 0) & (turn_now > 0) & (turn_next > 0) & (done == 0))


def turn_start(turn, floor, prev_turn, prev_floor):
    """Whether a row is a **turn start** (``ppo.py --v-rows turn_start``: the rows the combat critic V is trained and read at;
    `sts_train.chains`' module docs "The turn-start chain"; the offline V's rule): a combat row (``scalars.turn`` above 0)
    whose previous row of the same env and episode was out of combat or is none (``prev_turn`` 0: the caller writes 0 for an
    episode's first row), or stood on another floor (``scalars.floor``: the second fight of a kill straight into a fight), or
    in a lower turn. The one rule of the trainer's chain (`chains.turn_start_rows`) and of the evaluation's value report
    (`eval.turn_starts`). numpy arrays and torch tensors alike (comparison operators only)."""
    return (turn > 0) & ((prev_turn <= 0) | (floor != prev_floor) | (turn > prev_turn))


def map_select(turn, kind, mask, map_code: int):
    """Whether a row is a **map selection screen** (the rows the macro critic W is trained and read at under ``ppo.py --w-rows
    map``, and the rows the search's one room close closes a line at: `sts_train.search`'s module docs "The one room close",
    "The map selection screen"): out of combat (``scalars.turn`` 0), of the decision kind MAP (``map_code``), and its own
    mask offers a map node (a legal CHOOSE_OPTION action: ``mask[..., CHOOSE_OPTION_BASE:CONFIRM]``). A done room's Proceed
    row, the kind MAP with CONFIRM alone beside the potion verbs, is none. ``turn`` and ``kind`` ``[...]``, ``mask``
    ``[..., A]``. The one rule of the search's close (`search.Lookahead._expand`'s ``select``), the trainer's chain
    (`chains.map_rows`) and the evaluation's value report. numpy arrays and torch tensors alike."""
    return (turn == 0) & (kind == map_code) & (mask[..., CHOOSE_OPTION_BASE:CONFIRM] != 0).any(-1)


# The key forfeit (module docs "The key forfeit and its penalty"): the env's outcome, and ``ep_stats.forfeit_keys``' bits in
# `KEY_NAMES`' order (ruby, emerald, sapphire; schema 1.25).
FORFEIT_OUTCOME = "FORFEIT"
FORFEIT_KEY_BITS = (1, 2, 4)


def key_forfeit_on(config: dict | None) -> bool:
    """Whether an env config plays the key forfeit (``"sts": {"key_forfeit": true}``, schema 1.25; module docs)."""
    return bool(config) and config.get("game", "sts") == "sts" and bool((config.get("sts") or {}).get("key_forfeit"))


def plays_rule(config: dict | None, key: str) -> bool:
    """Whether env config ``config`` plays the rule of play ``key`` whose env default is on (``auto_claim_potions``,
    ``deck_select_no_potions``, ``afterstate_nodes``: `StsConfig::default` since 2026-11-01, the user's "one set of defaults";
    ``run_ends_at_kill`` since 2026-11-03, ``secret_portal_decline`` since 2026-11-11; `eval.DEFAULT_ON_RULES`): the key's value where an sts config sets it, else the
    env's default, which plays the rule in act and run episodes; a combat config that leaves the key out reads False as before
    (the four are inert there: no reward screen, no deck grid, no out-of-combat decision, no boss room's Proceed), and so
    does any other game's."""
    if not config or config.get("game", "sts") != "sts":
        return False
    sts = config.get("sts") or {}
    if key in sts:
        return bool(sts[key])
    return sts.get("episode", "combat") in ("act", "run")


def auto_claims_potions(config: dict | None) -> bool:
    """Whether env config ``config`` has the env claim reward potions (``"sts": {"auto_claim_potions": ...}``, the user's
    decision of 2026-10-20; notes/design.md "Reward potions auto-claimed (2026-10-20)": at every reward screen, after the gold,
    each claimable potion item is an auto-step; the env's default since 2026-11-01, so an act or run config that leaves the key
    out plays it, ``false`` leaves the items to the agent: `plays_rule`). A rule of play: the evaluation, the search's lines and
    the combat exit term's y° (`combat_exit.ExitSnapshots`' ``auto_potions``) follow it."""
    return plays_rule(config, "auto_claim_potions")


def deck_select_no_potions(config: dict | None) -> bool:
    """Whether env config ``config`` masks the potion verbs at DECK_SELECT (``"sts": {"deck_select_no_potions": ...}``, the
    user's decision of 2026-10-27; DESIGN §6 "Environment conventions"; the env's default since 2026-11-01, so an act or run
    config that leaves the key out plays it, ``false`` keeps the verbs: `plays_rule`). A rule of play like
    `auto_claims_potions`."""
    return plays_rule(config, "deck_select_no_potions")


def afterstate_nodes(config: dict | None) -> bool:
    """Whether env config ``config`` keeps the forced out-of-combat steps as decisions (``"sts": {"afterstate_nodes": ...}``,
    the user's design of 2026-10-28, docs/research/2026-10-28-afterstate-nodes-brief.md; `sts::mod`'s docs "Afterstate
    nodes": out of combat no single-legal decision is auto-applied, so a forced map click, a lone Proceed or Leave, a grid
    pick's Confirm are rows with one legal action, the map screen before every room the macro critic's afterstate; the env's
    default since 2026-11-01, so an act or run config that leaves the key out plays it, ``false`` auto-applies the forced steps
    as before: `plays_rule`). A rule of play like `auto_claims_potions`: a checkpoint trained without it plays with it on (a
    forced row is a no-op for the policy unless a potion is held; the search never roots one: `search.Lookahead.forced`), W
    there wants its refit. The search's forced rows (`search.Lookahead.forced_rows`, the bridge's) and ppo.py's
    ``--macro-forced-lambda`` read it."""
    return plays_rule(config, "afterstate_nodes")


def discard_only_for_waiting_potion(config: dict | None) -> bool:
    """Whether env config ``config`` masks DISCARD_POTION where no discard can pay (``"sts": {"discard_only_for_waiting_potion":
    ...}``, the user's rule of 2026-10-29; `sts::mod`'s docs "Discards only for a waiting potion"; **the env's default since
    2026-11-02**, the day it was built, the user's "one set of defaults": an sts config of any episode kind that leaves the key
    out plays it, ``false`` keeps a held potion's discard legal at every decision as before): DISCARD_POTION is legal only
    with every potion slot full, no Sozu, and an obtainable potion waiting at the decision (a reward screen's potion item,
    a shop potion the gold covers at its shown price, Knowing Skull's ask screen), in combat only for a playable Alchemize
    (the Silent's, since 2026-11-23: `combat_exit.WaitingPotionRule.alchemize_playable`). Unlike `plays_rule`'s
    three, the rule is not inert in a combat episode (no other discard is legal there under it), so a keyless combat config reads
    ``True`` as the env plays it. A rule of play like `auto_claims_potions` (`eval.PLAY_RULES`, `eval.DEFAULT_ON_RULES`): the
    evaluation and the bridge play the checkpoint's; the edits that set a slot's DISCARD bit by hand
    (`combat_exit.ExitSnapshots.ycirc`, `combat_charges.CombatCharges.edit`) follow it."""
    if not config or config.get("game", "sts") != "sts":
        return False
    return bool((config.get("sts") or {}).get("discard_only_for_waiting_potion", True))


def run_ends_at_kill(config: dict | None) -> bool:
    """Whether env config ``config`` ends the episode at a run-ending kill (``"sts": {"run_ends_at_kill": ...}``, the user's
    rule of 2026-11-03; `sts::mod`'s docs "A run-ending kill is terminal"; **the env's default since 2026-11-03**, the day it
    was built, the user's "one set of defaults", a bug fix: an act or run config that leaves the key out plays it, ``false``
    is the env of before: `plays_rule`): the step that kills the Heart, or Act 3's last boss in a run the VictoryRoom ends
    (no final act, or the three keys not held), ends the episode VICTORY with the done boss room's Proceed folded in (its
    floor credit and ``events.victory``, so the win's ``B`` is paid at the kill's row), where under the afterstate nodes of
    before that Proceed was one more MAP row of one legal action whose step paid them (the trailing row, nothing to decide;
    W read anything from 2.8 to 5.2 there for the certain 5). Every row before the kill, its events and the engine inputs
    are unchanged. Inert in a combat episode (no boss room's Proceed). **Without the afterstate nodes the kill is terminal
    whatever the key says** (the single-legal rule applied the Proceed inside the killing step before 2026-11-01), so an act
    or run config whose ``afterstate_nodes`` is ``false`` reads ``True``: the env's effective rule, which is what the
    play-rule warning compares (a checkpoint trained before the nodes, whose recorded config `eval.as_trained` reads with
    both keys ``false``, trained with the kill terminal and plays it so: no warning; one trained under the nodes without
    the key, between 2026-11-01 and 11-03, trained with the trailer and warns). A rule of play like `auto_claims_potions`
    (`eval.PLAY_RULES`, `eval.DEFAULT_ON_RULES`): the search's combat lines then close a kill as a terminal (its rewards
    alone: the win), where before they left combat alive at the trailing row and took the exit term or ``c_w * W`` there
    (`search`'s module docs "The combat exit term"); a macro line through the Heart closes ``act_end`` at the kill, not
    ``fight_end`` at the trailer."""
    if not config or config.get("game", "sts") != "sts":
        return False
    sts = config.get("sts") or {}
    if sts.get("episode", "combat") not in ("act", "run"):
        return bool(sts.get("run_ends_at_kill", False))  # (a combat config: inert, the key as said, else off as before)
    return bool(sts.get("run_ends_at_kill", True)) or not bool(sts.get("afterstate_nodes", True))


def secret_portal_decline(config: dict | None) -> bool:
    """Whether env config ``config`` declines the Secret Portal by rule (``"sts": {"secret_portal_decline": ...}``, the user's
    rule of 2026-11-11: the agent never takes the Secret Portal; `sts::mod`'s docs "The Secret Portal by rule"; **the env's
    default since 2026-11-11**, the day it was built, the user's "one set of defaults": an act or run config that leaves the
    key out plays it, ``false`` gives the agent the choice as before: `plays_rule`): at the event's first page (TheBeyond's
    one-time event; take the portal, or leave) the env clicks leave, an auto-step recorded as an input, so the agent never
    sees the choice and no run goes from an event room straight into the boss room: every floor ends at a map selection
    screen or a terminal (what the search's "+M ahead" close assumes). The event is drawn as before; a run that never meets
    it is the same under either setting. Inert in a combat episode (no event). A rule of play like `auto_claims_potions`
    (`eval.PLAY_RULES`, `eval.DEFAULT_ON_RULES`): a checkpoint trained with the choice plays with it taken for it."""
    return plays_rule(config, "secret_portal_decline")


def parse_forfeit_penalty(text) -> str | float | None:
    """``--forfeit-penalty`` (module docs): ``"hp"`` (the HP at the forfeit over the rule's ``hp_scale``), a number ``C >=
    0`` (finite; 0: none), or None/empty: none. Returns ``"hp"``, a float above 0, or None (no penalty). Raises ValueError."""
    if text is None:
        return None
    if isinstance(text, str):
        t = text.strip().lower()
        if t in ("", "0", "none", "off"):
            return None
        if t == "hp":
            return "hp"
        try:
            c = float(t)
        except ValueError:
            c = float("nan")
    else:
        c = float(text)
    if not (np.isfinite(c) and c >= 0):
        raise ValueError(f"the forfeit penalty is hp, a number >= 0 or 0 (none), not {text!r}")
    return c if c > 0 else None


class ForfeitPenalty:
    """The forfeit penalty of each step (module docs "The key forfeit and its penalty"): at a step whose ``ep_stats.outcome``
    is ``FORFEIT``, ``ep_stats.hp / hp_scale`` under ``"hp"`` or ``C`` under a constant; 0 elsewhere. Called on a step's (or a
    batch's) ``ep_stats`` rows; numpy arrays and torch tensors alike. The trainer subtracts it from the chain that pays it, a
    rule built with ``forfeit_penalty`` from its own reward (the search's lines)."""

    def __init__(self, schema: Schema, penalty, hp_scale: float = 80.0):
        self.penalty = parse_forfeit_penalty(penalty)
        if self.penalty is None:
            raise ValueError("ForfeitPenalty needs a penalty (hp or a number above 0)")
        self.hp_scale = float(hp_scale)
        self.col_outcome, self.col_hp = schema.col("ep_stats", "outcome"), schema.col("ep_stats", "hp")
        self.code = schema.code("outcome", FORFEIT_OUTCOME)

    def forfeited(self, stats):
        """The steps that ended by a forfeit (booleans of the rows' shape)."""
        return stats[..., self.col_outcome] == self.code

    def __call__(self, stats):
        f = self.forfeited(stats) * 1.0
        if self.penalty == "hp":
            return f * (stats[..., self.col_hp] * 1.0) / self.hp_scale
        return f * self.penalty


class CombatReward:
    """``r_t = (HP healed - HP lost) / hp_scale + progress credit + (at the winning step) the rest
    of the win bonus``, paid per decision (meant for gamma = 1).

    The progress credit realises "p x the drop in the enemies' total HP fraction": with ``H0`` the
    sum of the monsters' max HP at the combat's first decision, a step pays ``p * dmg_dealt / H0``,
    capped so that a combat never pays more than ``p`` in all (monsters that heal, and a slime's
    children, whose HP is not in ``H0``, would otherwise pay twice). The winning step then pays
    ``B`` minus what was paid. So:

    - a win totals ``net HP change / hp_scale + B``, whatever the damage dealt on the way;
    - a death totals ``-start HP / hp_scale + p * f``, ``f <= 1`` the fraction of ``H0`` dealt.

    State per env: ``h0`` and ``paid`` (the credit paid in the current combat). Every method works
    on numpy arrays and on torch tensors alike (arithmetic and ``clip`` only)."""

    def __init__(self, schema: Schema, win_bonus: float = 3.0, progress: float = 0.3, hp_scale: float = 80.0):
        if not 0 <= progress <= win_bonus:
            raise ValueError("need 0 <= progress <= win_bonus: a death must never outscore a win")
        self.win_bonus, self.progress, self.hp_scale = float(win_bonus), float(progress), float(hp_scale)
        col = schema.col
        self.healed, self.lost = col("events", "hp_healed"), col("events", "hp_lost")
        self.dealt, self.won = col("events", "dmg_dealt"), col("events", "combat_won")
        self.monster_id, self.max_hp = col("monsters", "monster_id"), col("monsters", "max_hp")

    def enemy_hp(self, monsters):
        """``H0`` for observations ``monsters [..., rows, cols]``: the monsters' summed max HP."""
        present = (monsters[..., self.monster_id] != 0) * 1.0
        return (monsters[..., self.max_hp] * present).sum(-1)

    # Whether `step` reads the step's ``ep_stats`` (`RunReward` in heart runs).
    needs_stats = False

    def step(self, h0, paid, events, done, next_h0, stats=None, terminal=None):
        """One transition of every env: ``events [N, E]`` of the step, ``done [N]`` (the episode
        ended in it) and ``next_h0 [N]`` (`enemy_hp` of the observation after it, which starts a
        new combat where ``done``); ``stats`` (the step's ``ep_stats [N, S]``) and ``terminal``
        (`ActReward.step`'s: the floor refund's) are unused here (no floor term).
        Returns ``(reward, h0, paid)`` with the state advanced."""
        events = events * 1.0
        credit = (self.progress * events[..., self.dealt] / h0.clip(min=1.0)).clip(min=0.0)
        credit = credit.clip(max=self.progress - paid)
        paid = paid + credit
        won = (events[..., self.won] > 0) * 1.0
        reward = (events[..., self.healed] - events[..., self.lost]) / self.hp_scale + credit
        reward = reward + won * (self.win_bonus - paid)
        d = done * 1.0
        return reward, h0 * (1.0 - d) + next_h0 * d, paid * (1.0 - d)


def hp_term_scale(hp_term, hp_scale: float) -> float:
    """The divisor of a rule's HP term from its ``hp_term`` argument (`ActReward`, `RunReward`,
    `make_rule`, `Rewarder`; module docs "The macro HP shaping knob"): the bool ``True`` is the
    rule's own ``hp_scale``; ``False`` or ``None`` is no HP term; any other number ``S >= 0`` is
    the scale itself (0: no HP term; ``S == hp_scale`` is the rule's own term, operation for
    operation). Returns the float divisor, 0.0 for none; a negative or NaN scale is refused."""
    if hp_term is True:
        return float(hp_scale)
    if hp_term is False or hp_term is None:
        return 0.0
    s = float(hp_term)
    if not s >= 0.0:
        raise ValueError(f"the HP term's scale divides the HP change: need it >= 0 (0: no HP term), not {hp_term!r}")
    return s


class ActReward:
    """The act reward (notes/archive/m3.review.md item 4; ``--reward act``), paid per decision at gamma = 1:

    ``r_t = (HP healed - HP lost) / hp_scale + p_floor * floor_delta + B * act_won``

    with ``p_floor = progress / ACT_FLOORS``: the combat reward's total progress credit ``p``
    (``--progress``, 0.3) spread over the 17 floors an act climbs (Neow's floor 0 to the boss's
    treasure room, floor 17, where ACT_END is), so climbing the whole act pays ``p`` and a start
    at floor ``k`` can still earn ``(17 - k) * p_floor``. ``B`` (``--win-bonus``, 5
    under ``--reward act``: `WIN_BONUS`) is paid at the step whose `ACT_WON_EVENT` column is positive (``victory``; or ``boss_won``
    through ``won_event``, the one switch). Death pays nothing beyond the HP lost (``hp_lost``
    already holds the fatal step's loss; a STALLED end puts the remaining HP there too), and gold,
    cards and relics pay nothing: the critic prices decks (the user's direction). Campfire heals
    count as healing (the net-HP principle).

    An act totals ``net HP / hp_scale + p_floor * floors climbed + B * won``.

    **The floor refund** (``floor_refund``; module docs; ``ppo.py --floor-refund``, the trainer's
    default): a terminal step that pays no ``B`` (``terminal`` and not `paid_win`: a death, a
    STALLED end, a cap's end where the caller ends the episode there) also pays ``-p_floor *
    ep_stats.floor``, the run's absolute floor at the end. A lost act then totals ``net HP /
    hp_scale - p_floor * k`` (``k`` the floor of its first observation: 0 from Neow), a won one as
    above. Off (the default here): the reward of before, operation for operation. Under the exam a
    death in the exam's fight refunds floor 18's credit (an old row's floor-16 treasure room and the
    exam's floor 18 are one ``floor_delta`` of 2 apart, so the sum still telescopes). It needs
    ``won_event`` ``victory`` (at ``boss_won`` the act's terminal step would pay no ``B``).

    **With the Act-2 exam** (``"sts": {"exam": ...}``, schema 1.12; notes/design.md "The Act-2
    exam"), unchanged code pays the exam's version of the act: ``ACT_END`` is no longer terminal
    and writes no ``victory``; the step that crosses it carries the heal into Act 2 as
    ``hp_healed`` (75% of the missing HP from A5, all of it below) and ``floor_delta`` 1 (floor
    17 to the exam's 18; 2 from an old scenario row whose boss sat on floor 15), so the floor term
    pays ``p_floor`` for the exam's floor (about 0.018 at the default ``p``, and a whole run
    from Neow to the exam 18 ``p_floor``); the exam's fight then pays its HP like any fight and
    its win writes ``victory``, so ``B`` is paid only when the exam is won. A death in the exam
    loses the HP left, as anywhere.

    The reward is a function of the step's ``events`` alone; `enemy_hp`/`step` keep `CombatReward`'s per-env
    state protocol (zeros, passed through), so `Rewarder` and the search treat both alike.
    Numpy arrays and torch tensors alike. ``hp_term=False`` leaves the HP term out (the macro
    reward of the two chains, module docs): the floor and win terms alone; a number ``S`` makes it
    ``(HP healed - HP lost) / S`` (`hp_term_scale`; the macro HP shaping knob), ``S == hp_scale``
    the term of before to the bit."""

    def __init__(
        self,
        schema: Schema,
        win_bonus: float = 3.0,
        progress: float = 0.3,
        hp_scale: float = 80.0,
        floors: int = ACT_FLOORS,
        won_event: str = ACT_WON_EVENT,
        hp_term: bool | float = True,
        floor_refund: bool = False,
        forfeit_penalty=None,
    ):
        if not 0 <= progress <= win_bonus:
            raise ValueError("need 0 <= progress <= win_bonus: a death must never outscore a win")
        if won_event not in ("victory", "boss_won"):
            raise ValueError(f"the act's win is events.victory or events.boss_won, not {won_event!r}")
        if floor_refund and won_event != "victory":
            raise ValueError("the floor refund pays back the credit at the terminal steps that pay no B: it needs the win "
                             f"at the episode's last step (won_event 'victory'), not {won_event!r}")
        self.win_bonus, self.progress, self.hp_scale = float(win_bonus), float(progress), float(hp_scale)
        self.floors, self.won_event = int(floors), won_event
        # The HP term's divisor (`hp_term_scale`): hp_scale under True, 0.0 (no term: the macro
        # reward, module docs) under False or 0, else the scale given (the macro HP shaping knob).
        self.hp_term = hp_term_scale(hp_term, self.hp_scale)
        self.p_floor = self.progress / self.floors
        col = schema.col
        self.healed, self.lost = col("events", "hp_healed"), col("events", "hp_lost")
        self.floor_delta, self.won = col("events", "floor_delta"), col("events", won_event)
        self.monster_id = col("monsters", "monster_id")
        # The floor refund (module docs): the run's floor at an episode's end, from the step's ep_stats.
        self.floor_refund = bool(floor_refund)
        self.end_floor = col("ep_stats", "floor")
        # The forfeit penalty (module docs "The key forfeit and its penalty"): None, the rule of before.
        self.forfeit = None if parse_forfeit_penalty(forfeit_penalty) is None else ForfeitPenalty(schema, forfeit_penalty,
                                                                                                    self.hp_scale)
        self.needs_stats = self.floor_refund or self.forfeit is not None

    def enemy_hp(self, monsters):
        """No state: zeros of the batch shape (the protocol of `CombatReward.enemy_hp`)."""
        return monsters[..., 0, self.monster_id] * 0.0

    def paid_win(self, events, stats):
        """1.0 where the step pays ``B`` (its won event's column is positive), else 0.0."""
        return (events[..., self.won] > 0) * 1.0

    def step(self, h0, paid, events, done, next_h0, stats=None, terminal=None):
        """One transition of every env (`CombatReward.step`'s signature; the state is unused and
        passed through; ``stats``, the step's ``ep_stats``, is read by `RunReward` in heart runs
        and by the floor refund). ``terminal`` (bool ``[N]``, read by the floor refund alone): the
        steps that end the episode with nothing bootstrapped after them, as the caller decides it
        (the env's terminated flag, and a cap's cut where ``--cap-terminal`` or the search's
        ``cap_terminal`` ends the episode there; ``done`` holds the truncations too). Returns
        ``(reward, h0, paid)``."""
        events = events * 1.0
        won = self.paid_win(events, stats)
        reward = self.p_floor * events[..., self.floor_delta]
        if self.hp_term:  # hp + (p_floor * floors): the sum of before, in its order (addition commutes exactly)
            reward = (events[..., self.healed] - events[..., self.lost]) / self.hp_term + reward
        reward = reward + self.win_bonus * won
        if self.floor_refund:
            reward = reward - self.refund(stats, terminal, won)
        if self.forfeit is not None:  # the forfeit penalty (module docs): a FORFEIT step's -HP / hp_scale or -C
            if stats is None:
                raise ValueError("the forfeit penalty reads the step's ep_stats (its outcome and HP): pass them")
            reward = reward - self.forfeit(stats)
        return reward, h0, paid

    def refund(self, stats, terminal, won):
        """The floor refund of each step (module docs): ``p_floor * ep_stats.floor`` where the step
        is ``terminal`` and pays no ``B`` (``won``, `paid_win`'s), else 0. Numpy and torch alike."""
        if stats is None or terminal is None:
            raise ValueError("the floor refund pays back p_floor x the run's floor at an episode's lost end: pass the step's "
                             "ep_stats and its terminal flags")
        lost = (terminal * 1.0) * (1.0 - won)
        return self.p_floor * (stats[..., self.end_floor] * 1.0) * lost

    def loss_refund(self, events, stats, terminal):
        """`refund` of each step with its own win test (`paid_win` of ``events``), whatever this
        rule's ``floor_refund``: the trainer applies it per chain from one tensor (``ppo.py``'s module
        docs "The floor refund"), its rules computing the task reward without it."""
        return self.refund(stats, terminal, self.paid_win(events * 1.0, stats))

    def lost_value(self, floor):
        """The return still to come from a state on ``floor`` (the run's counter, ``scalars.floor``)
        whose episode is lost from there on: ``-p_floor * floor`` under the floor refund (the refund
        at its end, after the floors to it paid their credit), 0 without (a loss pays nothing more).
        The search prices a macro line cut inside a fight under the x0-free critic as such a loss
        (`search`'s module docs "The x0-free macro critic")."""
        return -self.p_floor * (floor * 1.0) if self.floor_refund else floor * 0.0


class RunReward(ActReward):
    """The run reward (``--reward run``; the M5 plan's §1 item 1, decided by the user on
    2026-10-06; notes/design.md "M5 verification route"): the act reward over the whole run, paid
    per decision at gamma = 1,

    ``r_t = (HP healed - HP lost) / hp_scale + p_floor * floor_delta + B * victory + b * crossed``

    - ``B`` (``--win-bonus``, 5 under ``--reward run``: `WIN_BONUS`) is paid only at the step
      whose ``events.victory`` is 1: the run's VICTORY (the VictoryRoom after the Act-3 boss; at
      A20 after both Act-3 bosses, the game's own victory). A run episode's act ends are not
      terminal and write no ``victory`` (sts_env's run episodes, schema 1.13).
    - ``p_floor`` is the act reward's per-floor rate, ``progress / ACT_FLOORS`` (0.3/17 at the
      default ``--progress``): a whole run from Neow climbs about 51 floors (50 to the Act-3 boss,
      then the VictoryRoom; one more at A20's second boss), so its floors pay about 0.9; a run
      that dies is paid for how far it got.
    - The heals between acts (the next act's ``dungeonTransitionSetup``: all the missing HP below
      A5, 75% of it from A5) are healing like any other: the env writes them as ``hp_healed`` on
      the step that crosses the act's end, as the Act-2 exam does.
    - ``b`` (``--act-bonus``, default 0, a knob) is paid at each step whose ``events.act_delta``
      is positive: the crossings out of Act 1 and Act 2 (a run's Act 3 ends at VICTORY, which
      pays ``B`` instead; in a heart run also the crossing through SpireHeart's door into Act 4,
      Act 3's end with the three keys). With ``b`` 0 the run reward is `ActReward` on run
      episodes.

    **Heart runs** (``heart``: the episodes play the final act, `plays_final_act`; the user's
    decision of 2026-10-07, notes/design.md "Heart runs by default"): ``B`` is paid only at the
    VICTORY in Act 4's TrueVictoryRoom, the Heart killed (``ep_stats.heart_killed`` 1, so `step`
    needs the step's ``ep_stats``). A run that beats Act 3 without the three keys ends VICTORY in
    Act 3's VictoryRoom with no ``B``; its HP and floor terms count as anywhere. The floors of
    Act 4 (TheEnding: the rest site, the shop, the elite, the Heart and the TrueVictoryRoom, floors
    52-56 at A0, 53-57 at A20) pay the same ``p_floor``: Act 4's five floors pay 5/17 of an act's
    credit (about 0.09 at the default ``p``), so a whole heart run's floors pay about 1.0 against
    51 floors' 0.9, still far below ``B``; the heal into Act 4 is healing like any other.
    Without ``heart`` (``ppo.py --act3-only``, and every run before heart runs) ``B`` is paid at
    any VICTORY, today's reward exactly.

    Why these terms (the plan's argument): at gamma 1 the HP term telescopes to ``(HP_end -
    HP_start) / hp_scale``, and a death ends at 0 HP, so over a run it is shaping that adds only a
    small preference for a high-HP win; it no longer charges the agent for HP spent on elites the
    way an act-end cutoff did. The floor term gives a lost run a direction. **The floor refund**
    (``floor_refund``, `ActReward`'s; module docs; ``ppo.py --floor-refund``, the trainer's default
    since 2026-10-19) makes it shaping too: a run's terminal step that pays no ``B`` (a death, a
    STALLED end, a cap's end where it is a terminal, in heart runs a keyless Act-3 VICTORY) pays
    ``-p_floor * ep_stats.floor`` (the absolute floor: a heart run's last floor is 57 at A20, about
    1.0), so a lost run nets ``-p_floor * k`` from its floors (``k`` its first observation's floor)
    and the run's objective is proportional to the win probability (``b`` 0, the default; a lost run
    keeps ``b`` per crossing); without it the objective was
    ``B * P(win) + p_floor * E[floors]``, which pays a lost run for lasting longer. The act bonus
    ``b`` is not refunded. ``B`` trades HP
    against winning; the user expects to raise it toward infinity (winning is what matters) in a
    later experiment, with its own control. In a heart run it also trades the HP carried out of
    Act 3 (kept by a key-less VICTORY, lost by a death in Act 4) against the Heart.

    A function of the step's ``events`` (and in heart runs its ``ep_stats``), as `ActReward`
    (whose per-env state protocol it keeps, unused). Numpy arrays and torch tensors alike.
    ``hp_term=False`` is **the macro reward** of the two chains (module docs; ``ppo.py --chains
    semi``): ``p_floor * floor_delta + B * won + b * crossed``, the same ``B`` rule (the Heart alone
    in heart runs), no HP; a number ``S`` adds ``(HP healed - HP lost) / S`` to it (``ppo.py
    --macro-hp-scale``; `hp_term_scale`), ``S == hp_scale`` giving this reward to the bit. The
    floor refund is the same in every form (one definition of the floor term)."""

    def __init__(self, schema: Schema, win_bonus: float = 5.0, progress: float = 0.3, hp_scale: float = 80.0,
                 act_bonus: float = 0.0, heart: bool = False, hp_term: bool | float = True, floor_refund: bool = False,
                 forfeit_penalty=None):
        super().__init__(schema, win_bonus, progress, hp_scale, floors=ACT_FLOORS, won_event="victory", hp_term=hp_term,
                         floor_refund=floor_refund, forfeit_penalty=forfeit_penalty)
        if act_bonus < 0:
            raise ValueError(f"the act bonus is a bonus: need act_bonus >= 0, not {act_bonus}")
        self.act_bonus = float(act_bonus)
        self.act_delta = schema.col("events", "act_delta")
        self.heart = bool(heart)
        self.needs_stats = self.heart or self.floor_refund or self.forfeit is not None
        self.heart_killed = schema.col("ep_stats", "heart_killed") if self.heart else None

    def paid_win(self, events, stats):
        """`ActReward.paid_win`; in heart runs only where ``stats`` (the step's ``ep_stats``)
        say the Heart was killed (a VICTORY in the TrueVictoryRoom)."""
        won = super().paid_win(events, stats)
        if not self.heart:
            return won
        if stats is None:
            raise ValueError("the heart runs' reward pays B for the Heart alone (ep_stats.heart_killed): pass the step's ep_stats")
        return won * (stats[..., self.heart_killed] > 0)

    def step(self, h0, paid, events, done, next_h0, stats=None, terminal=None):
        """`ActReward.step` (the floor refund's ``terminal`` included), plus ``b`` at a step that
        crossed an act's end."""
        reward, h0, paid = super().step(h0, paid, events, done, next_h0, stats, terminal)
        crossed = (events[..., self.act_delta] > 0) * 1.0
        return reward + self.act_bonus * crossed, h0, paid


def combat_refund(floor_refund: bool, chains: str = "step", combat_exit: str = "w") -> bool:
    """Whether the combat chain's reward (V's: the run reward ``r`` of ``ppo.py``, the search's
    combat waves' rule, the value report's ``G``) pays the floor refund (module docs "The floor
    refund"): under ``--chains step`` (one chain) whenever the refund is on; under ``semi`` only with
    the exit ``w`` (``c_w * W(y')``, whose W carries the refunded level into V's targets: without the
    refund at a death in a fight, surviving into a lost run would be priced below dying), never
    under ``const_diff`` (``C + W(y') - W(y°)`` cancels W's floor level, so the combat chain never
    received the floor credit and has nothing to pay back: its survive-or-die gap stays C; the
    user's decision, 2026-10-19). The macro chain always pays it (where the run's floor credit was
    paid), a death inside a fight included."""
    return bool(floor_refund) and (chains != "semi" or combat_exit == "w")


# The annealed elite bonus (module docs): the acts whose elite wins pay it. Acts 1-3 hold the map's elites (the burning
# elite among them), which a route can take or avoid; Act 4's one elite (Shield and Spear) stands on TheEnding's only path,
# as the bosses do, so it pays none.
ELITE_BONUS_LAST_ACT = 3


def elite_bonus_at(bonus: float, anneal_steps: int, steps: int) -> float:
    """The elite bonus ``b`` after ``steps`` env steps of a run (module docs; ``ppo.py --elite-bonus B
    --elite-bonus-anneal-steps N``): ``B * max(0, 1 - steps / N)``, linear from ``B`` to 0 over the first ``N`` steps and 0
    after; ``N`` 0 is the constant ``B``. A restart continues the schedule with ``B`` its checkpoint's current ``b`` and ``N``
    its `elite_bonus_left`: ``b(B, N, s + s') == b(b(B, N, s), left(N, s), s')`` (exact up to float rounding)."""
    return _annealed(bonus, anneal_steps, steps, "the elite bonus")


def _annealed(value: float, anneal_steps: int, steps: int, what: str) -> float:
    """``value * max(0, 1 - steps / anneal_steps)`` (``anneal_steps`` 0: the constant ``value``); the schedules of the elite
    bonus and the hallway potion tax (`elite_bonus_at`, `potion_tax_at`), ``what`` naming it in the refusal."""
    if value < 0 or anneal_steps < 0:
        raise ValueError(f"{what} and its anneal are sizes: need both >= 0, not {value} and {anneal_steps}")
    if not value:
        return 0.0
    if not anneal_steps:
        return float(value)
    return float(value) * max(0.0, 1.0 - steps / anneal_steps)


def elite_bonus_left(anneal_steps: int, steps: int) -> int:
    """The anneal's steps still to go after ``steps`` env steps (`elite_bonus_at`): ``max(0, N - steps)``; 0 under ``N`` 0
    (the constant bonus, which a restart keeps constant: its ``b`` is ``B``)."""
    return max(0, int(anneal_steps) - int(steps)) if anneal_steps else 0


def elite_bonus_exit_refusal(chains: str, combat_exit: str) -> str | None:
    """Why the elite bonus is refused with these chains (module docs), or None: under ``"semi"`` the bonus is the macro
    chain's alone, and V's chain must not see it; with the exit ``w`` V's leave reward is ``c_w * W(y')``, whose W carries
    ``b`` times the elite wins still ahead (a first-order leak into V), so only ``const_diff`` (``C + W(y') - W(y°)``, both
    post-fight states: this elite's ``b`` is in neither, the later elites' cancel) goes with it. ``"step"``: one chain, V's
    own reward."""
    return milestone_exit_refusal(chains, combat_exit, "the elite wins still ahead")


def milestone_exit_refusal(chains: str, combat_exit: str, ahead: str) -> str | None:
    """Why a macro-chain bonus (the elite, key and boss bonuses: module docs) is refused with these chains, or None: under
    ``"semi"`` with the exit ``w`` V's leave reward ``c_w * W(y')`` carries ``b`` times ``ahead`` (the bonus's events still to
    come after the fight) into the combat chain (`elite_bonus_exit_refusal`'s argument)."""
    if chains == "semi" and combat_exit == "w":
        return (f"under --chains semi needs --combat-exit const_diff: with the exit w, V's leave reward c_w * W(y') carries b "
                f"times {ahead} into the combat chain")
    return None


def elite_bonus_wins(events, act, col_elite: int):
    """The steps that pay the elite bonus (module docs): an elite fight won (``events[..., col_elite]``, the
    ``elite_won`` column, positive) in Acts 1-3 (``act``, the act the step was taken in: ``scalars.act`` of its decision, or
    of the child after it, the same act: the step that wins a fight never leaves its act). Booleans of the broadcast shape;
    numpy arrays and torch tensors alike."""
    return (events[..., col_elite] > 0) & (act <= ELITE_BONUS_LAST_ACT)


# The annealed key and boss bonuses (module docs): the keys' scalar columns, in the order of the key bonus's per-key values
# (``--key-bonus "ruby,emerald,sapphire"``), their names (telemetry), and the acts whose boss wins pay the boss bonus (Act 4's
# boss is the Heart, which pays ``B``).
KEY_COLUMNS = ("ruby_key", "emerald_key", "sapphire_key")
KEY_NAMES = ("ruby", "emerald", "sapphire")
BOSS_BONUS_LAST_ACT = 3
BOSS_ACTS = (1, 2, 3, 4)  # the boss wins' telemetry by act (4: the Heart, never paid)


def parse_bonus_triple(text, what: str) -> tuple[float, float, float]:
    """A bonus given as one number (the same for the three) or three comma-separated numbers (``--key-bonus``: ruby, emerald,
    sapphire; ``--boss-bonus``: Acts 1, 2, 3), each finite and >= 0; a number or a sequence of three passes through (a
    checkpoint's record). Raises ValueError naming ``what``."""
    if isinstance(text, (int, float)):
        parts = [float(text)]
    elif isinstance(text, (list, tuple)):
        parts = [float(x) for x in text]
    else:
        try:
            parts = [float(x) for x in str(text).split(",")]
        except ValueError:
            parts = []
    if len(parts) == 1:
        parts = parts * 3
    if len(parts) != 3 or not all(np.isfinite(x) and x >= 0 for x in parts):
        raise ValueError(f"{what} is one number >= 0 or three comma-separated numbers >= 0, not {text!r}")
    return parts[0], parts[1], parts[2]


def format_bonus_triple(values) -> str:
    """A triple as ``--key-bonus`` / ``--boss-bonus`` take it, each value Python's repr (the float exactly: a restart's values
    are the checkpoint's to the bit)."""
    return ",".join(repr(float(x)) for x in values)


def key_bonus_at(bonus, anneal_steps: int, steps: int) -> tuple[float, float, float]:
    """The key bonus's three values after ``steps`` env steps of a run (module docs; ``ppo.py --key-bonus K
    --key-bonus-anneal-steps N``): each ``K_i * max(0, 1 - steps / N)``, the elite bonus's schedule (`elite_bonus_at`); a
    restart continues it with the checkpoint's current values and `elite_bonus_left`'s steps."""
    return tuple(_annealed(v, anneal_steps, steps, "the key bonus") for v in bonus)


def boss_bonus_at(bonus, anneal_steps: int, steps: int) -> tuple[float, float, float]:
    """The boss bonus's three values (Acts 1-3) after ``steps`` env steps of a run (``ppo.py --boss-bonus "b1,b2,b3"
    --boss-bonus-anneal-steps N``): `key_bonus_at`'s schedule."""
    return tuple(_annealed(v, anneal_steps, steps, "the boss bonus") for v in bonus)


def key_gains(keys_before, keys_after, done):
    """The keys each step obtained (module docs): ``[..., 3]`` booleans (ruby, emerald, sapphire), a key 0 at the step's
    decision (``keys_before``, the row's ``KEY_COLUMNS``) and 1 at the next row (``keys_after``) of the same episode (``done``
    False: a done step's next row is the next episode's first). Numpy arrays and torch tensors alike."""
    return (keys_after > 0) & (keys_before == 0) & ~done[..., None]


def boss_bonus_wins(events, act, col_boss: int):
    """The steps that pay the boss bonus (module docs): a boss fight won (``events[..., col_boss]``, the ``boss_won`` column,
    positive) in Acts 1-3 (``act``, the act of the step's decision: the Heart's kill is Act 4's). Booleans of the broadcast
    shape; numpy and torch alike."""
    return (events[..., col_boss] > 0) & (act >= 1) & (act <= BOSS_BONUS_LAST_ACT)


# The annealed hallway potion tax (module docs): the room whose fights it taxes (``scalars.room_kind``'s symbol at the fight's
# first decision: a MonsterRoom, a map M node or a ``?`` that rolled a fight), and the rooms whose fights' potions held at
# their first decision the telemetry reads (`HallwayFights`; MONSTER first: the hallway's).
POTION_TAX_ROOM = "MONSTER"
POTION_ROOMS = {"hallway": "MONSTER", "elite": "ELITE", "boss": "BOSS"}
POTION_BOSS_ACTS = (1, 2, 3, 4)  # the boss fights' potions per act too (``scalars.act`` at the fight's first decision; 4: the Heart)


def potion_tax_at(tax: float, anneal_steps: int, steps: int) -> float:
    """The hallway potion tax ``t`` after ``steps`` env steps of a run (module docs; ``ppo.py --hallway-potion-tax T
    --hallway-potion-tax-anneal-steps N``): ``T * max(0, 1 - steps / N)``, the elite bonus's schedule (`elite_bonus_at`); a
    restart continues it with ``T`` its checkpoint's current ``t`` and ``N`` its `potion_tax_left`."""
    return _annealed(tax, anneal_steps, steps, "the hallway potion tax")


def potion_tax_left(anneal_steps: int, steps: int) -> int:
    """The tax's anneal steps still to go after ``steps`` env steps: ``max(0, N - steps)``; 0 under ``N`` 0 (a constant tax)."""
    return elite_bonus_left(anneal_steps, steps)


def potion_actions(actions):
    """The player's potion verbs (module docs "The annealed hallway potion tax"): USE_POTION (``[USE_POTION_BASE,
    DISCARD_POTION_BASE)``) and DISCARD_POTION (``[DISCARD_POTION_BASE, SELECT_CARD_BASE)``) action ids; booleans of the
    actions' shape, numpy and torch alike."""
    return (actions >= USE_POTION_BASE) & (actions < SELECT_CARD_BASE)


def potion_uses(actions):
    """USE_POTION action ids alone (`potion_actions` without the discards)."""
    return (actions >= USE_POTION_BASE) & (actions < DISCARD_POTION_BASE)


class HallwayFights:
    """The hallway potion tax's per-env tracker on the host (module docs "The annealed hallway potion tax"; ``ppo.py
    --hallway-potion-tax``), for ``n`` envs of ``schema``, observed once per env step from the ring the env writes (`observe`,
    beside `combat_charges.CombatCharges`). Per env, of its current row: ``in_fight`` (a decision in a fight: ``scalars.turn``
    > 0), ``room`` (the fight's room: ``scalars.room_kind`` at the **first decision of its segment**, -1 out of a fight: the
    combat charges' room rule, consecutive combat rows one fight, so a Smoke Bomb's escape through a forced map edge into the
    next room's fight keeps the first room; an episode's first row starts a segment), ``entered`` (that fight began at a
    decision of the episode, not at the episode's first row: the telemetry's fights) and ``hall`` (the row is a decision in a
    hallway fight: in a fight whose room is a MonsterRoom's; the search reads it at its roots).

    `observe` with the step's ``actions`` (the actions the env just stepped, of the tracker's current rows) first marks the
    step **taxed** where the player's own action was a potion verb (`potion_actions`) at a ``hall`` row (``taxed_hist[step]``
    with ``history`` T > 0, bool ``[T, n]``), then moves to the new rows. The Fairy in a Bottle's use at a death, a potion
    drunk by a card or a relic, a potion gained: no action of the player's, never taxed; a discard at a reward screen after
    the fight: not a fight's row. ``stats`` (`take_stats`, summed since the last take): ``taxed``; per room of `POTION_ROOMS`
    the entered fights started (``fights_<room>``) and the potions held at their first decision (``held_<room>``: the slots
    whose ``potion_id`` is set), the boss fights' also per act (``fights_boss_act<A>``, ``held_boss_act<A>``: the act of the
    fight's first decision, `POTION_BOSS_ACTS`; Act 4's is the Heart); in entered hallway fights the potion uses and discards
    (``hallway_uses``, ``hallway_discards``). **A20's Act-3 double boss is one segment** (the second boss follows the first's
    kill with no decision out of combat: `chains`' row classes), so its second boss's start is not counted: the Act-3 boss
    count is one per run that reaches it, the potions those held entering the first. Costs a few vector operations per
    step; no pass, no device. `check` raises when a row was not observed (a driver that skipped `observe`)."""

    STATS = ("taxed", "hallway_uses", "hallway_discards", *(f"{k}_{r}" for r in POTION_ROOMS for k in ("fights", "held")),
             *(f"{k}_boss_act{a}" for a in POTION_BOSS_ACTS for k in ("fights", "held")))

    def __init__(self, schema: Schema, n: int, history: int = 0):
        self.n = int(n)
        self.c_turn, self.c_room, self.c_act = schema.col("scalars", "turn"), schema.col("scalars", "room_kind"), schema.col("scalars", "act")
        self.c_pid = schema.col("potions", "potion_id")
        sym = schema.enums["room_symbol"]
        self.hallway = sym.index(POTION_TAX_ROOM)
        self.room_codes = {r: sym.index(s) for r, s in POTION_ROOMS.items()}
        self.in_fight = np.zeros(self.n, dtype=bool)
        self.entered = np.zeros(self.n, dtype=bool)
        self.hall = np.zeros(self.n, dtype=bool)
        self.room = np.full(self.n, -1, dtype=np.int64)
        self.taxed_hist = np.zeros((int(history), self.n), dtype=bool) if history else None
        self.stats = dict.fromkeys(self.STATS, 0)

    def take_stats(self) -> dict[str, int]:
        """The counts since the last take (class docs), reset."""
        out, self.stats = self.stats, dict.fromkeys(self.STATS, 0)
        return out

    def observe(self, ring: dict, slot: int, done, actions=None, step: int | None = None) -> None:
        """The transition into ring row ``slot`` (each env's new row after a step; ``done [n]``: that step ended its episode,
        so the row is the next one's first). ``actions [n]`` (host ints, the step's: of the rows the tracker stands at), or
        None at a first observation: the step's taxed envs (class docs), written to ``taxed_hist[step]`` when ``step`` is
        given and the tracker keeps a history. Then a combat row of an env not in a fight, or one whose episode just
        ended, starts a segment (its room, whether entered, the telemetry's potions held); a row out of combat ends it."""
        done = np.asarray(done, dtype=bool)
        if actions is not None:
            a = np.asarray(actions)
            pot = potion_actions(a)
            taxed = self.hall & pot
            if step is not None and self.taxed_hist is not None:
                self.taxed_hist[step] = taxed
            mine = self.hall & self.entered
            use = potion_uses(a)
            st = self.stats
            st["taxed"] += int(taxed.sum())
            st["hallway_uses"] += int((mine & use).sum())
            st["hallway_discards"] += int((mine & pot & ~use).sum())
        sc = ring["scalars"][slot]
        combat = sc[:, self.c_turn] > 0
        start = combat & ~(self.in_fight & ~done)
        if start.any():
            i0 = np.flatnonzero(start)
            room = sc[i0, self.c_room].astype(np.int64)
            self.room[i0] = room
            ent = ~done[i0]
            self.entered[i0] = ent
            held = (ring["potions"][slot][i0, :, self.c_pid] != 0).sum(1)
            for r, code in self.room_codes.items():
                m = ent & (room == code)
                self.stats[f"fights_{r}"] += int(m.sum())
                self.stats[f"held_{r}"] += int(held[m].sum())
                if r == "boss" and m.any():  # ... and the boss fights' by act
                    act = sc[i0, self.c_act].astype(np.int64)
                    for a in POTION_BOSS_ACTS:
                        ma = m & (act == a)
                        self.stats[f"fights_boss_act{a}"] += int(ma.sum())
                        self.stats[f"held_boss_act{a}"] += int(held[ma].sum())
        self.room[~combat] = -1
        self.entered &= combat
        self.in_fight = combat
        self.hall = combat & (self.room == self.hallway)

    def check(self, ring: dict, slot: int) -> None:
        """Raises RuntimeError when the tracker has not observed ring row ``slot`` (`combat_charges.CombatCharges.check`'s
        guard: a driver that never calls `observe` would tax nothing, or the wrong fights, silently): a row whose being in a
        fight is not the tracker's."""
        stale = (ring["scalars"][slot][:, self.c_turn] > 0) != self.in_fight
        if stale.any():
            raise RuntimeError(f"the hallway fights' tracker has not observed ring row {slot} (envs {np.flatnonzero(stale)[:8].tolist()}"
                               f"{' ...' if stale.sum() > 8 else ''}): its driver must call HallwayFights.observe after every env "
                               "step, before the search")


# The key timing's telemetry (`KeyTiming`): the acts whose keys it splits, Act 3's final rest site (the map's last row, 1-based
# as ``paths.row`` reads it), and the ruby's timings at the first Act-3 boss fight.
KEY_ACTS = (1, 2, 3)
LAST_REST_ROW = 15
RUBY_TIMINGS = ("none", "earlier", "last")  # codes 0, 1, 2


class KeyTiming:
    """Where a run's keys are obtained, and the HP its first Act-3 boss fight starts with by the ruby's timing (the user's
    question of 2026-10-20 about key timing; telemetry under the act and run rewards in heart runs, whether the key forfeit is
    on or not): a host tracker for ``n`` envs of ``schema``, observed once per env step from the ring the env writes
    (`observe`, beside `HallwayFights`). Per env it keeps its last row's key flags (``scalars`` `KEY_COLUMNS`), act and whether
    that row stood at Act 3's final rest site (``scalars.act`` 3 and ``paths`` row 0's ``row`` `LAST_REST_ROW`: the current node
    on the map's last row, every node of which is a rest site), when the episode's ruby came (``ruby_when``: `RUBY_TIMINGS`, a
    ruby held at the episode's first row counted ``earlier``), and whether its first Act-3 boss fight was seen.

    ``stats`` (`take_stats`, summed since the last take): ``<key>_act<A>`` the keys obtained (0 -> 1 between a row and the next
    of the same episode: `key_gains`, the milestone bonus's rule) by the act of the obtaining step's decision; ``ruby_last`` the
    rubies obtained at Act 3's final rest site (its Recall, the key forfeit's last chance); ``boss3_<timing>`` and
    ``boss3_hp_<timing>`` the first Act-3 boss fights entered within an episode (the first combat row in a BOSS room of Act 3; a
    row start inside it does not count, nor A20's second boss, which follows the first in one segment) and the sum of their
    first decisions' HP fractions (``hp / max_hp``), by the ruby's timing then. A few vector operations per step, host only."""

    STATS = (*(f"{k}_act{a}" for k in KEY_NAMES for a in KEY_ACTS), "ruby_last",
             *(f"boss3_{t}" for t in RUBY_TIMINGS), *(f"boss3_hp_{t}" for t in RUBY_TIMINGS))

    def __init__(self, schema: Schema, n: int):
        self.n = int(n)
        col = schema.col
        self.c_keys = [col("scalars", c) for c in KEY_COLUMNS]
        self.c_act, self.c_turn, self.c_room = col("scalars", "act"), col("scalars", "turn"), col("scalars", "room_kind")
        self.c_hp, self.c_max_hp = col("scalars", "hp"), col("scalars", "max_hp")
        self.c_row = col("paths", "row")
        self.boss_code = schema.enums["room_symbol"].index("BOSS")
        self.keys = np.zeros((self.n, 3), dtype=bool)
        self.act = np.zeros(self.n, dtype=np.int64)
        self.last_rest = np.zeros(self.n, dtype=bool)
        self.ruby_when = np.zeros(self.n, dtype=np.int64)
        self.boss3 = np.zeros(self.n, dtype=bool)
        self.seen = np.zeros(self.n, dtype=bool)
        self.stats = dict.fromkeys(self.STATS, 0)

    def take_stats(self) -> dict:
        """The counts since the last take (class docs), reset."""
        out, self.stats = self.stats, dict.fromkeys(self.STATS, 0)
        return out

    def observe(self, ring: dict, slot: int, done) -> None:
        """The transition into ring row ``slot`` (each env's new row after a step; ``done [n]``: that step ended its episode,
        so the row is the next one's first; at a first observation every env's row is a first)."""
        done = np.asarray(done, dtype=bool)
        sc = ring["scalars"][slot]
        keys = sc[:, self.c_keys] > 0
        cont = self.seen & ~done  # the row follows a step of the same episode
        gained = key_gains(self.keys, keys, ~cont)  # [n, 3]
        st = self.stats
        if gained.any():
            for i, name in enumerate(KEY_NAMES):
                for a in KEY_ACTS:
                    st[f"{name}_act{a}"] += int((gained[:, i] & (self.act == a)).sum())
            st["ruby_last"] += int((gained[:, 0] & self.last_rest).sum())
            self.ruby_when = np.where(gained[:, 0], np.where(self.last_rest, 2, 1), self.ruby_when)
        first = ~cont  # an episode's first row: its keys held count as earlier, its fight (a row start's) not as entered
        act = sc[:, self.c_act].astype(np.int64)
        boss3 = (sc[:, self.c_turn] > 0) & (act == 3) & (sc[:, self.c_room] == self.boss_code)
        if first.any():
            self.ruby_when[first] = keys[first, 0].astype(np.int64)
            self.boss3[first] = boss3[first]
        new = cont & boss3 & ~self.boss3
        if new.any():
            frac = sc[:, self.c_hp] / np.maximum(sc[:, self.c_max_hp], 1).astype(np.float64)
            for code, t in enumerate(RUBY_TIMINGS):
                m = new & (self.ruby_when == code)
                st[f"boss3_{t}"] += int(m.sum())
                st[f"boss3_hp_{t}"] += float(frac[m].sum())
            self.boss3 |= new
        self.keys = keys
        self.act = act
        self.last_rest = (act == 3) & (ring["paths"][slot][:, 0, self.c_row] == LAST_REST_ROW)
        self.seen[:] = True


def make_rule(schema: Schema, mode: str, win_bonus: float = 3.0, progress: float = 0.3, act_bonus: float = 0.0,
              heart: bool = False, hp_term: bool | float = True, floor_refund: bool = False, forfeit_penalty=None,
              hp_scale: float = 80.0):
    """The stateful reward rule of a mode: `CombatReward`, `ActReward`, `RunReward` (with
    ``act_bonus``, which the other modes refuse unless it is 0, and ``heart``: the episodes are
    heart runs, `plays_final_act`), or None for ``events``. ``hp_scale`` is the HP term's divisor
    (module docs "The HP scale per class": `hp_scale_of` the run's env config; 80.0, the default,
    the Ironclad's). ``heart`` changes the run reward alone:
    an act episode ends at Act 1's end whether it plays the final act or not, and a combat
    episode never does. ``hp_term=False`` (or 0) gives the macro reward (module docs): the act or
    run reward without its HP term; a number ``S > 0`` the macro reward with the HP shaping term
    ``(healed - lost) / S`` (`hp_term_scale`); the combat and events modes have no such forms and
    refuse anything but ``True``. ``floor_refund`` (module docs "The floor refund"; off by default,
    the rule of before) is the act and run rewards' (every form of them): the combat and events
    modes have no floor term, so it changes nothing there (the trainer's default is on whatever
    its reward). ``forfeit_penalty`` (module docs "The key forfeit and its penalty"; None, the
    default: none) is the act and run rewards' too; the combat and events modes refuse one."""
    if mode not in REWARD_MODES:
        raise ValueError(f"reward mode must be one of {', '.join(REWARD_MODES)}, not {mode!r}")
    if act_bonus and mode != "run":
        raise ValueError(f"the act bonus is the run reward's (--reward run), not {mode!r}'s")
    if hp_term is not True and mode not in PLAYS_ON:
        raise ValueError(f"the macro reward (no HP term, or one of its own scale) is the act or run reward's, not {mode!r}'s")
    if parse_forfeit_penalty(forfeit_penalty) is not None and mode not in PLAYS_ON:
        raise ValueError(f"the forfeit penalty is the act or run reward's (a run's FORFEIT end), not {mode!r}'s")
    if mode == "combat":
        return CombatReward(schema, win_bonus, progress, hp_scale=hp_scale)
    if mode == "act":
        return ActReward(schema, win_bonus, progress, hp_scale=hp_scale, hp_term=hp_term, floor_refund=floor_refund,
                         forfeit_penalty=forfeit_penalty)
    if mode == "run":
        return RunReward(schema, win_bonus, progress, hp_scale=hp_scale, act_bonus=act_bonus, heart=heart, hp_term=hp_term,
                         floor_refund=floor_refund, forfeit_penalty=forfeit_penalty)
    return None


class Rewarder:
    """The reward of a batch of envs, step by step: `CombatReward`, `ActReward` or `RunReward`
    with the per-env state (``mode="combat"`` / ``"act"`` / ``"run"``; ``heart``: heart runs,
    `make_rule`; ``hp_term=False``: the macro reward, module docs; a number: its HP term's scale,
    `hp_term_scale`; ``floor_refund``: the floor refund, module docs; ``hp_scale``: the HP term's divisor, `hp_scale_of`
    the run's env config, module docs "The HP scale per class"), or ``events @ w``
    (``mode="events"``). Numpy arrays or torch tensors."""

    def __init__(self, schema: Schema, mode: str = "combat", weights: dict[str, float] | None = None,
                 win_bonus: float = 3.0, progress: float = 0.3, act_bonus: float = 0.0, heart: bool = False,
                 hp_term: bool | float = True, floor_refund: bool = False, forfeit_penalty=None, hp_scale: float = 80.0):
        self.mode = mode
        self.rule = make_rule(schema, mode, win_bonus, progress, act_bonus, heart, hp_term, floor_refund, forfeit_penalty,
                              hp_scale)
        self.w = weights_array(schema, weights)
        self._w_torch = None
        self.h0 = self.paid = None

    @property
    def needs_stats(self) -> bool:
        """Whether a call must pass the step's ``ep_stats`` (the run reward in heart runs, the
        floor refund; the refund also needs ``terminal``)."""
        return self.rule is not None and self.rule.needs_stats

    def reset(self, monsters) -> None:
        """Starts the state from the first observations' ``monsters [N, rows, cols]``."""
        if self.rule is not None:
            self.h0 = self.rule.enemy_hp(monsters)
            self.paid = self.h0 * 0.0

    def __call__(self, events, done, next_monsters, stats=None, terminal=None):
        """The reward ``[N]`` of one step (``events [N, E]``, ``done [N]``, ``stats`` its
        ``ep_stats [N, S]``, needed in heart runs and by the floor refund: `needs_stats`;
        ``terminal [N]``, the steps that end the episode with no bootstrap, needed by the floor
        refund: `ActReward.step`); ``next_monsters`` is the observation after the step."""
        if self.rule is not None:
            r, self.h0, self.paid = self.rule.step(self.h0, self.paid, events, done, self.rule.enemy_hp(next_monsters), stats,
                                                   terminal)
            return r
        if isinstance(events, np.ndarray):
            return events.astype(np.float32) @ self.w
        if self._w_torch is None or self._w_torch.device != events.device:
            self._w_torch = weight_vector_from(self.w).to(events.device)
        return events.float() @ self._w_torch


def weights_array(schema: Schema, weights: dict[str, float] | None = None) -> np.ndarray:
    """A float32 ``[E]`` array aligned with the ``events`` columns (numpy)."""
    w = np.zeros(schema["events"].shape[-1], dtype=np.float32)
    for name, value in (weights or DEFAULT_WEIGHTS).items():
        w[schema.col("events", name)] = value
    return w


def weight_vector_from(w: np.ndarray):
    import torch

    return torch.from_numpy(w)


def weight_vector(schema: Schema, weights: dict[str, float] | None = None):
    """``weights_array`` as a float32 torch tensor."""
    return weight_vector_from(weights_array(schema, weights))


def parse_weights(spec: str | None) -> dict[str, float]:
    """``"hp_lost=-0.025,combat_won=1"`` -> dict (None/empty -> the defaults)."""
    if not spec:
        return dict(DEFAULT_WEIGHTS)
    out = {}
    for part in spec.split(","):
        k, v = part.split("=")
        out[k.strip()] = float(v)
    return out
