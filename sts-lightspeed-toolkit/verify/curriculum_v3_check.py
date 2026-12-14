"""CPU-only deterministic validation for curriculum v3 combat scenarios."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bindings"), str(ROOT / "build" / "core" / "Release")]
from sts_rl import native  # noqa: E402
from sts_rl.obs import decode, describe_action  # noqa: E402

ACT_CONFIRM = native.ACT_CONFIRM
ACT_CHOOSE = native.ACT_CHOOSE
ACT_END = native.ACT_END_TURN

# These priorities are fixed and deterministic. Focus cards and setup are preferred, but defense is
# selected whenever it prevents currently forecast damage. Multi-select always chooses the weakest cards.
POWER = {"Footwork", "After Image", "Noxious Fumes", "Infinite Blades", "Accuracy", "Envenom",
         "Tools of the Trade", "Caltrops", "Wraith Form", "Phantasmal Killer", "Well-Laid Plans"}
DEFENSE = {"Leg Sweep", "Backflip", "Dash", "Piercing Wail", "Dodge and Roll", "Blur", "Cloak and Dagger",
           "Deflect", "Escape Plan", "Footwork", "Wraith Form", "Malaise"}
FINISHERS = {"Skewer", "Eviscerate", "Grand Finale", "Corpse Explosion", "Catalyst", "Storm of Steel"}
WEAK_CARDS = {"Strike", "Defend", "Prepared", "Slice", "Neutralize", "Survivor", "Dagger Spray"}
DRAW_LOOP_GUARD = {"Acrobatics", "Calculated Gamble", "Expertise", "Backflip", "Dagger Throw", "Prepared"}


def action_candidates(obs, mask, focus=None):
    d = decode(obs)
    hand = d.get("hand", [])
    alive = [m for m in d.get("monsters", []) if not m["dead"]]
    target = min(alive, key=lambda m: (m["hp"], m["slot"]))["slot"] if alive else 0
    incoming = sum(int(m.get("damage", "0").split("x")[0]) *
                   (int(m.get("damage", "0").split("x")[1]) if "x" in str(m.get("damage", "0")) else 1)
                   for m in alive if m.get("intent") == "ATTACK")
    player = d.get("player", {})
    urgent_defense = incoming > int(player.get("block", 0))
    options = []
    for slot, h in enumerate(hand):
        if not h["playable"]:
            continue
        card = str(h["card"] or "").removesuffix("+")
        actions = [slot * 5 + (target if h["target"] else 0)]
        actions = [a for a in actions if mask[a]]
        if not actions:
            continue
        if urgent_defense and card in DEFENSE:
            score = 160
        elif focus and card == focus:
            score = 140
        elif card in POWER:
            score = 110 if int(player.get("turn", 0)) <= 2 else 75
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
        # When an attack is imminent, do not play low-impact attacks ahead of a defensive card.
        if urgent_defense and card not in DEFENSE and card not in POWER:
            score -= 30
        options.append((score, -slot, actions[0], card))
    return sorted(options, reverse=True), d


def choose_screen(obs, mask):
    legal = [int(i) for i in np.flatnonzero(mask)]
    if not legal:
        return None
    # Card-grid multi-select enters a confirmable state after the required number of picks.
    if ACT_CONFIRM in legal:
        return ACT_CONFIRM
    choices = decode(obs).get("choices", [])
    choice_off, choice_count, choice_width = native.OBS_LAYOUT["choices"]
    choice_block = np.asarray(obs[choice_off:choice_off + choice_count * choice_width]).reshape(choice_count, choice_width)
    selected = {idx for idx, q in enumerate(choice_block) if q[3] > 0}
    choice_actions = [a for a in legal if ACT_CHOOSE <= a < ACT_CONFIRM and (a - ACT_CHOOSE) not in selected]
    task, pick = int(round(float(obs[26]))), int(round(float(obs[27])))
    if choice_actions:
        if ACT_CONFIRM in legal and pick <= 0:
            return ACT_CONFIRM
        card_priority = {n: 100 for n in POWER | DEFENSE}
        card_priority.update({"Catalyst": 85, "Blade Dance": 85, "Tactician": 80, "Reflex": 80,
                              "Sneaky Strike": 75, "Corpse Explosion": 78})
        choice_by_idx = {c["index"]: c for c in choices}
        def rank(action):
            c = choice_by_idx.get(action - ACT_CHOOSE, {})
            what = str(c.get("what", "")).split("+")[0]
            value = card_priority.get(what, 10)
            if task != 22 and what in {"Tactician", "Reflex"}:
                value = -20
            # RETAIN task 22 keeps high value; discard/exhaust/select tasks shed weak cards or trigger payoffs.
            return (value if task == 22 else -value, -(action - ACT_CHOOSE))
        return max(choice_actions, key=rank)
    if ACT_CONFIRM in legal:
        return ACT_CONFIRM
    return legal[0]


def focus_evidence(row, result):
    focus = row["focus"]
    if row["source"].startswith("synthetic_synergy_"):
        theme = row["source"].split("_")[2]
        if theme == "discard":
            return any(any(token in event for token in ("Tactician", "Reflex")) for event in result["trace"] if ":CHOOSE[" in event)
        if theme == "shiv":
            return result["played"].get("Blade Dance", 0) > 0 and result["played"].get("Shiv", 0) > 0
        if theme == "poison":
            return (result["played"].get("Catalyst", 0) > 0 and
                    any(result["played"].get(n, 0) > 0 for n in ("Deadly Poison", "Bouncing Flask", "Noxious Fumes", "Corpse Explosion")))
    if focus in {"Tactician", "Reflex"}:
        return any(f":CHOOSE[21]:{focus}" in event for event in result["trace"])
    if focus in native.CARD_NAMES:
        return any(e["card"] == focus and e["effective"] for e in result.get("focus_effects", []))
    # Relic counters are not part of public observations. These proxies require the actual triggering mechanism.
    relic_trace = result["trace"]
    if focus in {"Tingsha", "Tough Bandages"}:
        return any(":CHOOSE[21]:" in t for t in relic_trace)
    if focus == "Chemical X":
        return result["played"].get("Skewer", 0) > 0
    if focus in {"Wrist Blade", "Kunai", "Shuriken", "Ornamental Fan"}:
        return result["played"].get("Shiv", 0) >= (1 if focus == "Wrist Blade" else 3)
    if focus == "Letter Opener":
        skill_names = {"Acrobatics", "Backflip", "Leg Sweep", "Dodge and Roll", "Blur", "Calculated Gamble",
                       "Footwork", "Piercing Wail", "Prepared", "Reflex", "Tactician", "Tools of the Trade"}
        by_turn = Counter()
        for event in relic_trace:
            if ":" not in event or ":CHOOSE[" in event or ":END[" in event or ":EFFECT[" in event:
                continue
            turn, card = event.split(":", 1)
            if card.removesuffix("+") in skill_names:
                by_turn[turn] += 1
        return max(by_turn.values(), default=0) >= 3
    if focus == "Dead Branch":
        return result["played"].get("Adrenaline", 0) > 0
    if focus == "Runic Pyramid":
        return bool(result.get("retained_cards_observed"))
    if focus == "Ice Cream":
        return any("energy=" in t and int(t.split("energy=")[-1].split(",")[0]) > 0 for t in relic_trace if ":END[" in t)
    if focus == "Snecko Eye":
        base_cost = {"Wraith Form": 2, "Corpse Explosion": 2, "Leg Sweep": 2, "Dash": 2}
        return any(cost != base_cost[name] for name, costs in result.get("played_costs", {}).items() if name in base_cost for cost in costs)
    if focus == "Mummified Hand":
        return any(any(power in t for power in ("Footwork", "Noxious Fumes", "After Image", "Infinite Blades"))
                   and any(u.startswith(t.split(":")[0] + ":") for u in relic_trace if u != t)
                   for t in relic_trace)
    if focus == "Sundial":
        return any(turn > 0 and energy >= 5 for turn, energy in result.get("turn_start_energies", {}).items())
    if focus == "Sozu":
        return bool(result.get("opening_energy", 0) >= 4)
    if focus == "Unceasing Top":
        plays_by_turn = Counter()
        for event in relic_trace:
            if ":" not in event or ":CHOOSE[" in event or ":END[" in event or ":EFFECT[" in event:
                continue
            plays_by_turn[event.split(":", 1)[0]] += 1
        return max(plays_by_turn.values(), default=0) > 7 or any("hand=0" in t for t in relic_trace if ":END[" in t)
    if focus == "Sozu":
        return False
    if focus == "Velvet Choker":
        return any(sum(1 for x in relic_trace if x.startswith(f"T{t}:") and ":CHOOSE[" not in x and not x.endswith("]")) >= 6 for t in range(20))
    return False


def play_one(row, max_steps=500):
    env = native.Env()
    env.start_combat(row)
    trace = []
    played = Counter()
    effect_events = []
    retained_cards_observed = False
    last_end_hand = set()
    last_end_turn = -1
    end_turns = 0
    played_costs = {}
    turns = 0
    turn_start_energies = {}
    played_this_turn = Counter()
    last_turn = -1
    no_progress = 0
    previous = None
    opening_energy = None
    for _ in range(max_steps):
        if env.done:
            break
        obs = np.asarray(env.observe())
        mask = np.asarray(env.mask(), dtype=np.uint8)
        d = decode(obs)
        current_turn_seen = int(d.get("player", {}).get("turn", 0))
        if current_turn_seen not in turn_start_energies and "player" in d:
            turn_start_energies[current_turn_seen] = int(d["player"].get("energy", 0))
        if opening_energy is None and "player" in d:
            opening_energy = int(d["player"].get("energy", 0))
        if last_end_turn >= 0 and current_turn_seen > last_end_turn:
            current_names = {str(h["card"]).removesuffix("+") for h in d.get("hand", [])}
            retained_cards_observed = retained_cards_observed or (len(d.get("hand", [])) > 5 and bool(last_end_hand & current_names))
            last_end_hand.clear()
            last_end_turn = -1
        played_card = None
        if d.get("screen") != "BATTLE" or any(ACT_CHOOSE <= int(a) < ACT_CONFIRM for a in np.flatnonzero(mask)):
            action = choose_screen(obs, mask)
            if action is None:
                return {"win": False, "hp_loss": None, "turns": turns, "played": dict(played),
                        "trace": trace, "failure": "no valid selection action"}
        else:
            current_turn = int(d.get("player", {}).get("turn", 0))
            if current_turn != last_turn:
                played_this_turn.clear()
                last_turn = current_turn
            turns = max(turns, current_turn)
            options, _ = action_candidates(obs, mask, row.get("focus") if row.get("focus") in native.CARD_NAMES else None)
            options = [opt for opt in options if not (opt[3] in DRAW_LOOP_GUARD and played_this_turn[opt[3]] >= 1)]
            if options:
                _, _, action, card = options[0]
                played_card = card.removesuffix("+")
                played[card] += 1
                played_this_turn[card] += 1
                slot = -options[0][1]
                played_costs.setdefault(card.removesuffix("+"), []).append(int(d["hand"][slot]["cost"]))
                trace.append(f"T{turns}:{card}")
            elif mask[ACT_END]:
                action = ACT_END
                end_turns += 1
                last_end_hand = {str(h["card"]).removesuffix("+") for h in d.get("hand", [])}
                last_end_turn = int(d.get("player", {}).get("turn", 0))
                trace.append(f"T{turns}:END[energy={d.get('player', {}).get('energy', 0)},retain={sum(h['retain'] for h in d.get('hand', []))},hand={len(d.get('hand', []))}]")
            else:
                valid = np.flatnonzero(mask)
                if not len(valid):
                    return {"win": False, "hp_loss": None, "turns": turns, "played": dict(played),
                            "trace": trace, "failure": "no legal action"}
                action = int(valid[0])
        if ACT_CHOOSE <= int(action) < ACT_CONFIRM:
            choice_idx = int(action) - ACT_CHOOSE
            selected = next((c.get("what", "?") for c in d.get("choices", []) if c.get("index") == choice_idx), "?")
            trace.append(f"T{turns}:CHOOSE[{int(round(float(obs[26])))}]:{selected}")
        before = (int(d.get("player", {}).get("hp", d.get("hp", 0))), len(trace), env.steps)
        if not env.step(int(action)):
            return {"win": False, "hp_loss": None, "turns": turns, "played": dict(played),
                    "trace": trace, "failure": "invalid action"}
        if played_card == row.get("focus"):
            after = decode(np.asarray(env.observe()))
            before_mons = d.get("monsters", [])
            after_mons = after.get("monsters", [])
            before_hp_sum = sum(m["hp"] for m in before_mons if not m["dead"])
            after_hp_sum = sum(m["hp"] for m in after_mons if not m["dead"])
            before_poison = sum(m.get("status", {}).get("POISON", 0) for m in before_mons)
            after_poison = sum(m.get("status", {}).get("POISON", 0) for m in after_mons)
            before_block = d.get("player", {}).get("block", 0)
            after_block = after.get("player", {}).get("block", 0)
            before_status = d.get("player", {}).get("status", {})
            after_status = after.get("player", {}).get("status", {})
            status_gain = any(v > before_status.get(k, 0) for k, v in after_status.items())
            monster_status_change = any(before_mons[i].get("status", {}) != after_mons[i].get("status", {})
                                        for i in range(min(len(before_mons), len(after_mons))))
            shiv_gain = sum(h["card"] == "Shiv" for h in after.get("hand", [])) - sum(h["card"] == "Shiv" for h in d.get("hand", []))
            task_open = float(np.asarray(env.observe())[26]) != 0
            effective = (before_hp_sum > after_hp_sum or after_poison > before_poison or after_block > before_block
                         or shiv_gain > 0 or status_gain or monster_status_change or task_open or len(after.get("hand", [])) > len(d.get("hand", []))
                         or any(h["retain"] for h in after.get("hand", [])))
            event = {"card": played_card, "damage": max(0, before_hp_sum - after_hp_sum),
                     "block_gain": max(0, after_block - before_block), "poison_gain": max(0, after_poison - before_poison),
                     "shiv_gain": max(0, shiv_gain), "status_gain": status_gain,
                     "monster_status_change": monster_status_change, "effective": bool(effective)}
            effect_events.append(event)
            trace.append(f"T{turns}:EFFECT[{played_card}]={event}")
        if env.steps == previous:
            no_progress += 1
        else:
            no_progress = 0
        previous = env.steps
        if no_progress >= 8:
            return {"win": False, "hp_loss": None, "turns": turns, "played": dict(played),
                    "trace": trace, "failure": "no_unpick / no progress loop"}
    if not env.done:
        return {"win": False, "hp_loss": None, "turns": turns, "played": dict(played),
                "trace": trace, "failure": "step timeout"}
    final = decode(np.asarray(env.observe()))
    hp_loss = max(0, int(row["hp"]) - int(final["hp"]))
    return {"win": bool(env.won), "hp_loss": hp_loss, "turns": turns, "played": dict(played),
            "played_costs": played_costs, "focus_effects": effect_events,
            "retained_cards_observed": retained_cards_observed, "opening_energy": opening_energy,
            "turn_start_energies": turn_start_energies, "trace": trace, "end_turns": end_turns,
            "steps": int(env.steps), "final_hp": int(final["hp"])}


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def save(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="*", help="JSONL files; default is all curriculum v3 outputs")
    parser.add_argument("--write-losses", action="store_true", help="write measured HP loss back to human_hp_loss")
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed-tries", type=int, default=1, help="try consecutive seeds and keep the best legal script line")
    args = parser.parse_args()
    files = [Path(p) for p in args.files] if args.files else [
        ROOT.parent / "data" / "sts_human" / name for name in (
            "synthetic_single_card_relic_v3.jsonl", "synthetic_synergy_discard_v3.jsonl",
            "synthetic_synergy_shiv_v3.jsonl", "synthetic_synergy_poison_v3.jsonl")]
    totals = Counter()
    failed = []
    for path in files:
        rows = load(path)
        for idx, row in enumerate(rows):
            focus = row["focus"]
            best = None
            for seed_offset in range(max(1, args.seed_tries)):
                candidate = dict(row)
                candidate["seed"] = int(row["seed"]) + seed_offset
                trial = play_one(candidate, args.max_steps)
                observed = focus_evidence(candidate, trial)
                trial["focus_played"] = observed
                hp = trial["hp_loss"] if trial["hp_loss"] is not None else 10_000
                score = (0 if trial["win"] and observed and hp <= 3 else 1,
                         0 if trial["win"] else 1, 0 if observed else 1, 0 if hp <= 5 else 1,
                         0 if hp <= 3 else 1, hp)
                if best is None or score < best[0]:
                    best = (score, candidate, trial)
                if score[0] == 0:
                    break
            _, chosen, result = best
            row["seed"] = chosen["seed"]
            result["seed_tries"] = seed_offset + 1
            focus_played = result["focus_played"]
            result["human_hp_loss_before"] = row["human_hp_loss"]
            if result["hp_loss"] is not None and args.write_losses:
                row["human_hp_loss"] = float(result["hp_loss"])
            elif result["hp_loss"] is not None and int(row["human_hp_loss"]) != result["hp_loss"]:
                result["loss_mismatch"] = True
            if result["win"] and result["hp_loss"] <= 5 and focus_played:
                totals["pass"] += 1
            else:
                failed.append((path.name, idx, row, result))
            totals["fights"] += 1
            totals["wins"] += int(result["win"])
            totals["zero_loss"] += int(result.get("hp_loss") == 0)
            totals["loss_le3"] += int(result.get("hp_loss") is not None and result["hp_loss"] <= 3)
            totals["loss_le5"] += int(result.get("hp_loss") is not None and result["hp_loss"] <= 5)
            print(json.dumps({"file": path.name, "row": idx, "focus": focus, "encounter": native.ENCOUNTER_NAMES[row["encounter"]],
                              "win": result["win"], "hp_loss": result["hp_loss"], "turns": result["turns"],
                              "focus_played": focus_played, "focus_effects": result.get("focus_effects", []),
                              "played": result["played"], "trace": result["trace"],
                              "failure": result.get("failure"), "loss_mismatch": result.get("loss_mismatch", False)}, ensure_ascii=False))
        if args.write_losses:
            save(path, rows)
    print(f"SUMMARY fights={totals['fights']} wins={totals['wins']} zero_loss={totals['zero_loss']} "
          f"hp_le3={totals['loss_le3']} hp_le5={totals['loss_le5']} full_gate={totals['pass']}")
    if failed:
        print(f"FAILURES {len(failed)}")
        for path_name, idx, row, result in failed:
            print(f"  {path_name}[{idx}] {row['focus']} {result}")
    if totals["wins"] != totals["fights"] or totals["pass"] != totals["fights"]:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
