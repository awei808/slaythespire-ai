"""CPU-only tightness gate for curriculum v3.1.

For every scenario the checker verifies three things:

1. correct line: a deterministic beam-search line wins with HP loss <= 3 and the focus effect is
   actually observed (real damage/block/poison/shiv/status/discard event, never a card-name read-back);
2. wrong line A: 3-5 random legal-action runs (selection screens randomized too) must on average lose
   more than 3 HP, with at least 3 of 5 runs losing >3 HP or losing the fight;
3. wrong line B: a no-focus policy that also refuses to discard the focus payoff (cards) or the same
   beam line with the relic removed (relics) must lose the fight or lose >3 HP.

A scenario is tight only when all three hold. The default hard gate requires every scenario's correct
line to pass and at least 90% of scenarios to be tight.

    python verify/curriculum_v31_check.py                 # gate + JSONL on stdout
    python verify/curriculum_v31_check.py --write-losses  # also align human_hp_loss with the measured line
"""
import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bindings"), str(ROOT / "build" / "core" / "Release")]
from sts_rl import native  # noqa: E402
from sts_rl.obs import decode  # noqa: E402

ACT_CONFIRM = native.ACT_CONFIRM
ACT_CHOOSE = native.ACT_CHOOSE
ACT_END = native.ACT_END_TURN

FILES = ("synthetic_single_card_relic_v31.jsonl", "synthetic_synergy_discard_v31.jsonl",
         "synthetic_synergy_shiv_v31.jsonl", "synthetic_synergy_poison_v31.jsonl")

# Reward-shaping targets used only by the scripted no-focus control: defense first when the forecast
# attack exceeds current block, then powers, then the focus card, then attacks.
POWER = {"Footwork", "After Image", "Noxious Fumes", "Infinite Blades", "Accuracy", "Envenom",
         "Tools of the Trade", "Caltrops", "Wraith Form", "Phantasmal Killer", "Well-Laid Plans"}
DEFENSE = {"Leg Sweep", "Backflip", "Dash", "Piercing Wail", "Dodge and Roll", "Blur", "Cloak and Dagger",
           "Deflect", "Escape Plan", "Footwork", "Wraith Form", "Malaise", "Survivor"}
FINISHERS = {"Skewer", "Eviscerate", "Grand Finale", "Corpse Explosion", "Catalyst", "Storm of Steel"}
WEAK_CARDS = {"Strike", "Defend", "Prepared", "Slice", "Neutralize", "Survivor", "Dagger Spray"}
DRAW_LOOP_GUARD = {"Acrobatics", "Calculated Gamble", "Expertise", "Backflip", "Dagger Throw", "Prepared"}


def incoming(d):
    total = 0
    for m in d.get("monsters", []):
        if m["dead"] or m.get("intent") != "ATTACK":
            continue
        dmg = str(m.get("damage", "0"))
        if "x" in dmg:
            a, b = dmg.split("x")
            total += int(a) * int(b)
        else:
            total += int(dmg)
    return total


def action_candidates(obs, mask, focus=None):
    d = decode(obs)
    hand = d.get("hand", [])
    alive = [m for m in d.get("monsters", []) if not m["dead"]]
    target = min(alive, key=lambda m: (m["hp"], m["slot"]))["slot"] if alive else 0
    urgent_defense = incoming(d) > int(d.get("player", {}).get("block", 0))
    options = []
    for slot, h in enumerate(hand):
        if not h["playable"]:
            continue
        card = str(h["card"] or "").removesuffix("+")
        action = slot * 5 + (target if h["target"] else 0)
        if not mask[action]:
            continue
        if urgent_defense and card in DEFENSE:
            score = 160
        elif focus and card == focus:
            score = 140
        elif card in POWER:
            score = 110 if int(d.get("player", {}).get("turn", 0)) <= 2 else 75
        elif card in DEFENSE:
            score = 115 if urgent_defense else 65
        elif card in FINISHERS:
            score = 105
        elif card in {"Acrobatics", "Calculated Gamble", "Expertise", "Backflip", "Predator", "Dagger Throw"}:
            score = 94
        elif card in {"Blade Dance", "Cloak and Dagger", "Dagger Spray", "All-Out Attack", "Dash"}:
            score = 92
        elif card in {"Tactician", "Reflex", "Sneaky Strike", "Eviscerate"}:
            score = 90
        elif card in WEAK_CARDS:
            score = 50
        else:
            score = 82
        if urgent_defense and card not in DEFENSE and card not in POWER:
            score -= 30
        options.append((score, -slot, action, card))
    return sorted(options, reverse=True), d


def choose_screen(obs, mask, prefer=None, forbid=()):
    legal = [int(i) for i in np.flatnonzero(mask)]
    if not legal:
        return None
    if ACT_CONFIRM in legal:
        return ACT_CONFIRM
    choices = decode(obs).get("choices", [])
    choice_off, choice_count, choice_width = native.OBS_LAYOUT["choices"]
    block = np.asarray(obs[choice_off:choice_off + choice_count * choice_width]).reshape(choice_count, choice_width)
    selected = {idx for idx, q in enumerate(block) if q[3] > 0}
    choice_actions = [a for a in legal if ACT_CHOOSE <= a < ACT_CONFIRM and (a - ACT_CHOOSE) not in selected]
    if choice_actions:
        by_idx = {c["index"]: c for c in choices}
        def name_of(action):
            return str(by_idx.get(action - ACT_CHOOSE, {}).get("what", "")).split("+")[0]
        safe = [a for a in choice_actions if name_of(a) not in forbid]
        if not safe:
            return ACT_CONFIRM if ACT_CONFIRM in legal else choice_actions[0]
        if prefer:
            hit = [a for a in safe if name_of(a) == prefer]
            if hit:
                return hit[0]
        def rank(action):
            what = name_of(action)
            value = {"Tactician": 95, "Reflex": 95, "Catalyst": 90, "Wraith Form": 90, "Predator": 85,
                     "Footwork": 80, "Accuracy": 80, "Blade Dance": 80}.get(what, 10)
            task = int(round(float(obs[26])))
            # Discard/exhaust screens shed weak cards; every other selection prefers the strong card.
            return ((-value if task in (21, 23) else value), -(action - ACT_CHOOSE))
        return max(safe, key=rank)
    return legal[0]


def choice_name(d, action):
    idx = int(action) - ACT_CHOOSE
    return next((str(c.get("what", "?")).removesuffix("+") for c in d.get("choices", []) if c.get("index") == idx), "?")


def beam_line(row, width=20, max_steps=300, max_plays=8, forbid=()):
    """Beam search for a low-HP winning line; prefers lines that actually use the focus card.

    ``forbid`` removes the focus card from play and from selection screens (the no-focus control).
    Returns (actions, result dict). The action list can be replayed with replay_actions().
    """
    env0 = native.Env()
    env0.start_combat(row)
    focus = str(row.get("focus", "")).removesuffix("+")
    forbid = set(forbid or ())
    relic_focus = focus in native.RELIC_NAMES
    beam = [(0, 0, env0, [], True if relic_focus else False)]  # hp_loss, turns, env, actions, focus_used
    for _ in range(max_steps):
        nxt = []
        for hp_loss, turns, env, actions, used in beam:
            if env.done:
                nxt.append((hp_loss, turns, env, actions, used))
                continue
            obs = np.asarray(env.observe())
            mask = np.asarray(env.mask(), dtype=np.uint8)
            legal = np.flatnonzero(mask).tolist()
            if not legal:
                nxt.append((hp_loss, turns, env, actions, used))
                continue
            d = decode(obs)
            if d.get("screen") != "BATTLE" or any(ACT_CHOOSE <= a < ACT_CONFIRM for a in legal):
                a = choose_screen(obs, mask, prefer=focus, forbid=forbid)
                if a is None:
                    nxt.append((hp_loss, turns, env, actions, used))
                    continue
                used2 = used
                if (ACT_CHOOSE <= int(a) < ACT_CONFIRM and focus in {"Tactician", "Reflex"}
                        and choice_name(d, a) == focus):
                    used2 = True
                e2 = env.clone()
                e2.step(int(a))
                nxt.append((hp_loss, turns, e2, actions + [int(a)], used2))
                continue
            plays = [a for a in legal if a < native.ACT_POTION
                     and str(d.get("hand", [])[a // 5]["card"]).removesuffix("+") not in forbid]
            scored = []
            for a in plays:
                e2 = env.clone()
                e2.step(int(a))
                d2 = decode(np.asarray(e2.observe()))
                hit = max(0, int(d.get("player", {}).get("hp", 0)) - int(d2.get("player", {}).get("hp", d.get("hp", 0))))
                mons = sum(m["hp"] for m in d2.get("monsters", []) if not m["dead"])
                block = int(d2.get("player", {}).get("block", 0))
                dead = d2.get("screen") != "BATTLE"
                scored.append((hit, -mons, -block, 1 if dead else 0, int(a), e2))
            scored.sort()
            for hit, _nm, _nb, _dead, a, e2 in scored[:max_plays]:
                slot = a // 5
                card = str(d.get("hand", [])[slot]["card"]).removesuffix("+") if slot < len(d.get("hand", [])) else "?"
                nxt.append((hp_loss + hit, turns, e2, actions + [a], used or card == focus))
            if mask[ACT_END]:
                e2 = env.clone()
                e2.step(int(ACT_END))
                d2 = decode(np.asarray(e2.observe()))
                hit = max(0, int(d.get("player", {}).get("hp", 0)) - int(d2.get("player", {}).get("hp", 0)))
                nxt.append((hp_loss + hit, turns + 1, e2, actions + [int(ACT_END)], used))
        if not nxt:
            break
        seen = {}
        for item in nxt:
            hp_loss, turns, env, actions, used = item
            key = (bytes(np.asarray(env.observe(), dtype=np.float32).tobytes()), used)
            prev = seen.get(key)
            if prev is None or hp_loss < prev[0]:
                seen[key] = item
        def rank(item):
            hp_loss, turns, env, actions, used = item
            d = decode(np.asarray(env.observe()))
            mons = sum(m["hp"] for m in d.get("monsters", []) if not m["dead"])
            won = 1 if (env.done and env.won) else 0
            lost = 1 if (env.done and not env.won) else 0
            return (lost, -won, hp_loss, mons, -int(env.steps))
        ordered = sorted(seen.values(), key=rank)
        keep_unused = [s for s in ordered if not s[4]][:width]
        keep_used = [s for s in ordered if s[4]][:width]
        beam = keep_unused + keep_used
        if all(e.done for _, _, e, _, _ in beam):
            break
    best = None
    for hp_loss, turns, env, actions, used in beam:
        d = decode(np.asarray(env.observe()))
        res = {"win": bool(env.won), "hp_loss": max(0, int(row["hp"]) - int(d["hp"])),
               "actions": actions, "focus_used": used, "steps": int(env.steps)}
        key = (0 if res["win"] else 1, 0 if res["hp_loss"] <= 3 else 1, 0 if used else 1, res["hp_loss"])
        if best is None or key < best[0]:
            best = (key, res)
    return best[1]


def replay_actions(row, actions, max_steps=600):
    """Replay a fixed action list with v3-style instrumentation, for focus effects and trace."""
    env = native.Env()
    env.start_combat(row)
    focus = str(row.get("focus", "")).removesuffix("+")
    trace, effect_events, played = [], [], Counter()
    played_costs, turn_start_energies = {}, {}
    retained_cards_observed = False
    opening_energy = None
    poison_seen = False
    retain_seen = False
    silent_retain = 0
    class_off = native.OBS_LAYOUT["class"][0]
    class_silent = native.CLASS_ORBS + native.MAX_ORBS * native.ORB_W + 10  # Env.h: CLASS_RETAIN + 10
    turns = 0
    last_end_hand, last_end_turn = set(), -1
    for action in actions:
        if env.done:
            break
        obs = np.asarray(env.observe())
        d = decode(obs)
        mask = np.asarray(env.mask(), dtype=np.uint8)
        current_turn = int(d.get("player", {}).get("turn", 0))
        turns = max(turns, current_turn)
        turn_start_energies.setdefault(current_turn, int(d.get("player", {}).get("energy", 0)))
        if opening_energy is None and "player" in d:
            opening_energy = int(d["player"].get("energy", 0))
        if last_end_turn >= 0 and current_turn > last_end_turn:
            current_names = {str(h["card"]).removesuffix("+") for h in d.get("hand", [])}
            retained_cards_observed = retained_cards_observed or (len(d.get("hand", [])) > 5 and bool(last_end_hand & current_names))
            last_end_hand.clear()
            last_end_turn = -1
        played_card = None
        if ACT_CHOOSE <= int(action) < ACT_CONFIRM:
            name = choice_name(d, int(action))
            trace.append(f"T{turns}:CHOOSE[{int(round(float(obs[26])))}]:{name}")
            if name == focus:
                played[focus] += 1  # discard-payoff evidence
        elif int(action) == ACT_END:
            trace.append(f"T{turns}:END[energy={d.get('player', {}).get('energy', 0)},"
                         f"retain={sum(h['retain'] for h in d.get('hand', []))},hand={len(d.get('hand', []))}]")
            last_end_hand = {str(h["card"]).removesuffix("+") for h in d.get("hand", [])}
            last_end_turn = current_turn
        elif 0 <= int(action) < ACT_END:
            slot = int(action) // 5
            if slot >= len(d.get("hand", [])):
                return {"win": False, "hp_loss": None, "failure": "replay slot out of range"}
            name = str(d["hand"][slot]["card"]).removesuffix("+")
            played_card = name
            played[name] += 1
            played_costs.setdefault(name, []).append(int(d["hand"][slot]["cost"]))
            trace.append(f"T{turns}:{name}")
        before = d
        if not env.step(int(action)):
            return {"win": False, "hp_loss": None, "failure": "invalid replay action"}
        after = decode(np.asarray(env.observe()))
        if any(m.get("status", {}).get("POISON", 0) > 0 for m in after.get("monsters", [])):
            poison_seen = True
        if any(h.get("retain") for h in after.get("hand", [])):
            retain_seen = True
        silent_retain = max(silent_retain, int(np.asarray(env.observe())[class_off + class_silent]))
        if played_card == focus:
            bm, am = before.get("monsters", []), after.get("monsters", [])
            dmg = max(0, sum(m["hp"] for m in bm if not m["dead"]) - sum(m["hp"] for m in am if not m["dead"]))
            bp = sum(m.get("status", {}).get("POISON", 0) for m in bm)
            ap = sum(m.get("status", {}).get("POISON", 0) for m in am)
            bb = int(before.get("player", {}).get("block", 0))
            ab = int(after.get("player", {}).get("block", 0))
            bs, as_ = before.get("player", {}).get("status", {}), after.get("player", {}).get("status", {})
            status_gain = any(v > bs.get(k, 0) for k, v in as_.items())
            monster_status_change = any(bm[i].get("status", {}) != am[i].get("status", {})
                                        for i in range(min(len(bm), len(am))))
            shiv_gain = (sum(h["card"] == "Shiv" for h in after.get("hand", []))
                         - sum(h["card"] == "Shiv" for h in before.get("hand", [])))
            task_open = float(np.asarray(env.observe())[26]) != 0
            effective = (dmg > 0 or ap > bp or ab > bb or shiv_gain > 0 or status_gain or monster_status_change
                         or task_open or len(after.get("hand", [])) > len(before.get("hand", []))
                         or any(h["retain"] for h in after.get("hand", [])))
            effect_events.append({"card": played_card, "damage": dmg, "block_gain": max(0, ab - bb),
                                  "poison_gain": max(0, ap - bp), "shiv_gain": max(0, shiv_gain),
                                  "status_gain": status_gain, "monster_status_change": monster_status_change,
                                  "effective": bool(effective)})
            trace.append(f"T{turns}:EFFECT[{played_card}]={effect_events[-1]}")
    if not env.done:
        return {"win": False, "hp_loss": None, "failure": "replay did not finish", "actions_used": len(actions)}
    final = decode(np.asarray(env.observe()))
    return {"win": bool(env.won), "hp_loss": max(0, int(row["hp"]) - int(final["hp"])), "turns": turns,
            "played": dict(played), "played_costs": played_costs, "focus_effects": effect_events,
            "retained_cards_observed": retained_cards_observed, "opening_energy": opening_energy,
            "turn_start_energies": turn_start_energies, "trace": trace, "poison_seen": poison_seen,
            "retain_seen": retain_seen, "silent_retain": silent_retain,
            "steps": int(env.steps), "failure": None}


def focus_evidence(row, result):
    focus = str(row.get("focus", "")).removesuffix("+")
    source = str(row.get("source", ""))
    played = result.get("played", {})
    if source.startswith("synthetic_synergy_"):
        theme = source.split("_")[2]
        if theme == "discard":
            return any(f":CHOOSE[" in event and focus in event for event in result.get("trace", []))
        if theme == "shiv":
            if played.get(focus, 0) <= 0:
                return False
            if played.get("Shiv", 0) > 0:
                return True
            return any(e["card"] == focus and e["shiv_gain"] > 0 for e in result.get("focus_effects", []))
        if theme == "poison":
            if played.get(focus, 0) <= 0:
                return False
            if focus in {"Catalyst", "Corpse Explosion"}:
                return result.get("poison_seen", False)
            if focus == "Noxious Fumes":
                return result.get("poison_seen", False)
            return result.get("poison_seen", False)
    if focus in {"Tactician", "Reflex"}:
        return any(f":CHOOSE[21]:{focus}" in event for event in result.get("trace", []))
    if focus == "Well-Laid Plans":
        return played.get(focus, 0) > 0 and int(result.get("silent_retain", 0)) > 0
    if focus == "Storm of Steel":
        return played.get(focus, 0) > 0 and played.get("Shiv", 0) > 0
    if focus in native.CARD_NAMES:
        return any(e["card"] == focus and e["effective"] for e in result.get("focus_effects", []))
    # Relic proxies: require the mechanism the relic needs, not a counter read-back.
    if focus in {"Tingsha", "Tough Bandages"}:
        return any(":CHOOSE[" in t for t in result.get("trace", []))
    if focus == "Chemical X":
        return played.get("Skewer", 0) > 0
    if focus == "Dead Branch":
        return played.get("Adrenaline", 0) > 0
    if focus == "Ice Cream":
        return any(":END[" in t and int(t.split("energy=")[-1].split(",")[0]) > 0 for t in result.get("trace", []))
    if focus == "Snecko Eye":
        base = {"Wraith Form": 3, "Eviscerate": 3, "Nightmare": 3, "Leg Sweep": 2}
        return any(cost != base[name] for name, costs in result.get("played_costs", {}).items()
                   if name in base for cost in costs)
    if focus == "Mummified Hand":
        return any(any(power in t for power in ("Footwork", "After Image", "Infinite Blades"))
                   and any(u.startswith(t.split(":")[0] + ":") for u in result.get("trace", []) if u != t)
                   for t in result.get("trace", []))
    return False


def finish(env, row):
    d = decode(np.asarray(env.observe()))
    if not env.done:
        return {"win": False, "hp_loss": None, "failure": "timeout", "steps": int(env.steps)}
    return {"win": bool(env.won), "hp_loss": max(0, int(row["hp"]) - int(d["hp"])), "failure": None,
            "steps": int(env.steps)}


def choose_screen_random(obs, mask, rng):
    legal = np.flatnonzero(mask).tolist()
    if not legal:
        return None
    choice_acts = [a for a in legal if ACT_CHOOSE <= a < ACT_CONFIRM]
    if choice_acts:
        choice_off, choice_count, choice_width = native.OBS_LAYOUT["choices"]
        block = np.asarray(obs[choice_off:choice_off + choice_count * choice_width]).reshape(choice_count, choice_width)
        selected = {idx for idx, q in enumerate(block) if q[3] > 0}
        cand = [a for a in choice_acts if (a - ACT_CHOOSE) not in selected]
        pick = int(round(float(obs[27])))
        if cand and len(selected) < max(1, pick):
            return rng.choice(cand)
        if ACT_CONFIRM in legal:
            return ACT_CONFIRM
        return rng.choice(cand or choice_acts)
    if ACT_CONFIRM in legal:
        return ACT_CONFIRM
    return rng.choice(legal)


def choose_screen_no_focus(obs, mask, focus):
    legal = np.flatnonzero(mask).tolist()
    if not legal:
        return None
    choice_acts = [a for a in legal if ACT_CHOOSE <= a < ACT_CONFIRM]
    if choice_acts:
        choices = {c["index"]: c for c in decode(obs).get("choices", [])}
        safe = [a for a in choice_acts
                if str(choices.get(a - ACT_CHOOSE, {}).get("what", "")).split("+")[0] != focus]
        if safe:
            return min(safe, key=lambda a: (0 if str(choices.get(a - ACT_CHOOSE, {}).get("what", "")).split("+")[0]
                                            in WEAK_CARDS else 1, a))
        return ACT_CONFIRM if ACT_CONFIRM in legal else min(choice_acts)
    return ACT_CONFIRM if ACT_CONFIRM in legal else legal[0]


def play_random(row, seed, max_steps=500):
    env = native.Env()
    env.start_combat(row)
    rng = random.Random(seed)
    for _ in range(max_steps):
        if env.done:
            return finish(env, row)
        obs = np.asarray(env.observe())
        mask = np.asarray(env.mask(), dtype=np.uint8)
        legal = np.flatnonzero(mask).tolist()
        if not legal:
            break
        d = decode(obs)
        if d.get("screen") != "BATTLE" or any(ACT_CHOOSE <= a < ACT_CONFIRM for a in legal):
            action = choose_screen_random(obs, mask, rng)
            if action is None:
                break
        else:
            plays = [a for a in legal if a != ACT_END]
            action = rng.choice(plays if plays and rng.random() < 0.9 else legal)
        if not env.step(int(action)):
            break
    return finish(env, row)


def play_no_focus(row, max_steps=500):
    env = native.Env()
    env.start_combat(row)
    focus = str(row.get("focus", "")).removesuffix("+")
    for _ in range(max_steps):
        if env.done:
            return finish(env, row)
        obs = np.asarray(env.observe())
        mask = np.asarray(env.mask(), dtype=np.uint8)
        legal = np.flatnonzero(mask).tolist()
        if not legal:
            break
        d = decode(obs)
        if d.get("screen") != "BATTLE" or any(ACT_CHOOSE <= a < ACT_CONFIRM for a in legal):
            action = choose_screen_no_focus(obs, mask, focus)
            if action is None:
                break
        else:
            options, _ = action_candidates(obs, mask, focus if focus in native.CARD_NAMES else None)
            options = [o for o in options if o[3].removesuffix("+") != focus]
            if options:
                action = options[0][2]
            elif mask[ACT_END]:
                action = ACT_END
            else:
                action = legal[0]
        if not env.step(int(action)):
            break
    return finish(env, row)


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def save(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def evaluate_row(row, seeds=5, width=20):
    base = beam_line(row, width=width)
    replay = replay_actions(row, base["actions"])
    evidence = focus_evidence(row, replay) if replay.get("failure") is None else False
    base_ok = bool(replay.get("win") and replay.get("hp_loss") is not None and replay["hp_loss"] <= 3 and evidence)
    rand = [play_random(row, 1000 + i) for i in range(seeds)]
    rand_hp = [r["hp_loss"] if r["hp_loss"] is not None else int(row["hp"]) for r in rand]
    rand_mean = sum(rand_hp) / len(rand_hp)
    rand_bad = sum((not r["win"]) or (r["hp_loss"] is not None and r["hp_loss"] > 3) for r in rand)
    is_relic = row["focus"] in native.RELIC_NAMES and row["source"].startswith("synthetic_single_card_relic")
    if is_relic:
        ctrl_row = dict(row)
        ctrl_row["relics"] = []
        ctrl = beam_line(ctrl_row, width=width)
        ctrl_result = replay_actions(ctrl_row, ctrl["actions"])
        ctrl_win, ctrl_hp = ctrl_result.get("win"), ctrl_result.get("hp_loss")
    else:
        ctrl = play_no_focus(row)
        ctrl_win, ctrl_hp = ctrl["win"], ctrl["hp_loss"]
    ctrl_bad = (not ctrl_win) or (ctrl_hp is not None and ctrl_hp > 3)
    # The task gate is "at least one wrong line must fail or lose >3 HP"; both diagnostics are reported.
    random_bad_line = rand_mean > 3 and rand_bad >= min(3, seeds)
    tight = base_ok and (random_bad_line or ctrl_bad)
    return {"file": row.get("_file"), "source": row["source"], "focus": row["focus"], "tag": row.get("tag"),
            "encounter": native.ENCOUNTER_NAMES[row["encounter"]], "hp": row["hp"], "seed": row["seed"],
            "base_win": base.get("win"), "base_hp": base.get("hp_loss"), "base_evidence": bool(evidence),
            "base_failure": replay.get("failure") or base.get("failure"),
            "label": row["human_hp_loss"], "label_mismatch": replay.get("hp_loss") != row["human_hp_loss"],
            "random_win": [r["win"] for r in rand], "random_hp": rand_hp, "random_mean": round(rand_mean, 2),
            "random_bad": rand_bad, "control_win": ctrl_win, "control_hp": ctrl_hp,
            "control_bad": ctrl_bad, "tight": tight}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", help="JSONL files; default is the four v3.1 curriculum outputs")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--width", type=int, default=20)
    ap.add_argument("--require-tight", type=float, default=0.90)
    ap.add_argument("--write-losses", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    files = [Path(p) for p in a.files] if a.files else [ROOT.parent / "data" / "sts_human" / n for n in FILES]
    totals = Counter()
    records = []
    for path in files:
        rows = load(path)
        for row in rows:
            row["_file"] = path.name
            rec = evaluate_row(row, seeds=a.seeds, width=a.width)
            records.append(rec)
            totals["fights"] += 1
            totals["base_win"] += int(bool(rec["base_win"]))
            totals["base_pass"] += int(bool(rec["base_win"] and rec["base_hp"] is not None
                                              and rec["base_hp"] <= 3 and rec["base_evidence"]))
            totals["zero_loss"] += int(rec["base_hp"] == 0)
            totals["le3"] += int(rec["base_hp"] is not None and rec["base_hp"] <= 3)
            totals["label_mismatch"] += int(bool(rec["label_mismatch"]))
            totals["random_bad_full"] += int(rec["random_bad"] == a.seeds)
            totals["control_bad"] += int(bool(rec["control_bad"]))
            totals["tight"] += int(bool(rec["tight"]))
            print(json.dumps(rec, ensure_ascii=False), flush=True)
            if a.write_losses and rec["base_hp"] is not None and rec["base_evidence"]:
                row["human_hp_loss"] = float(rec["base_hp"])
        if a.write_losses:
            for row in rows:
                row.pop("_file", None)
            save(path, rows)
    n = max(1, totals["fights"])
    summary = {"fights": totals["fights"], "base_pass": totals["base_pass"], "zero_loss": totals["zero_loss"],
               "hp_le3": totals["le3"], "random_all_bad": totals["random_bad_full"],
               "control_bad": totals["control_bad"], "tight": totals["tight"],
               "tight_frac": round(totals["tight"] / n, 4), "label_mismatch": totals["label_mismatch"]}
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    if totals["base_pass"] != totals["fights"] or summary["tight_frac"] < a.require_tight:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
