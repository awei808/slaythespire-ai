"""Probe card-select screens: capture DISCARD (Survivor) / RETAIN (Well-Laid Plans) states, compare the
model's greedy choice with a 1-ply search label.

    python examples/silent_a20/card_select_probe.py --weights runs/.../weights.pt --task both --n 10 --turns 2

The trigger card is forced (Survivor / Well-Laid Plans) so the screen actually appears; the model itself chooses on the
select screen.  The search clones the simulator state for every candidate pick (subset for multi-pick), rolls out with
the frozen greedy model for --turns turns, and scores win + remaining HP.  This measures (a) how often the model's
first pick matches the search-best and (b) the cost of labelling RETAIN/DISCARD screens.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "bindings"))

from agent import ACT_CHOICE, block, no_unpick  # noqa: E402
from eval import load_agent  # noqa: E402
from sts_rl import N_ACTIONS, native  # noqa: E402

ACT_END_TURN = 80
ACT_CONFIRM = N_ACTIONS - 1
TASK_DISCARD, TASK_RETAIN = 21, 22
NAMES = list(native.CARD_NAMES)
CARD = {n: i for i, n in enumerate(NAMES)}
RELICS = {n: i for i, n in enumerate(native.RELIC_NAMES)}
ENC = {n: i for i, n in enumerate(native.ENCOUNTER_NAMES)}


def make_scenario(seed, deck, encounter="Cultist", hp=70, max_hp=70, relics=("Ring Of The Snake",)):
    return {"seed": int(seed), "ascension": 20, "modifier": 0, "floor": 1, "act": 1,
            "hp": hp, "max_hp": max_hp, "gold": 0, "character": "SILENT", "room": 4,
            "encounter": ENC[encounter], "deck": deck, "relics": [[RELICS[r], 0] for r in relics],
            "potions": []}


def starter():
    strike, defend = native.CARD_IDS.index("Strike_G"), native.CARD_IDS.index("Defend_G")
    return [[strike, 0]] * 5 + [[defend, 0]] * 5 + \
           [[CARD["Neutralize"], 0], [CARD["Survivor"], 0], [CARD["Ascender's Bane"], 0]]


def wlp_deck():
    strike, defend = native.CARD_IDS.index("Strike_G"), native.CARD_IDS.index("Defend_G")
    return [[CARD["Well-Laid Plans"], 0]] + [[defend, 0]] * 2 + [[strike, 0]] * 2


def policy_action(agent, env, force_card=None, played=set()):
    o = torch.as_tensor(np.asarray(env.observe())[None], device=agent.device if hasattr(agent, "device") else "cuda")
    m = torch.as_tensor(np.asarray(env.mask())[None], dtype=torch.bool, device=o.device)
    with torch.no_grad():
        dist, _ = agent.dist_value(o, no_unpick(o, m))
    model = int(dist.logits.argmax(-1)[0])
    if force_card is not None and force_card not in played:
        hand = block(o, "hand")[0]
        for slot in range(hand.shape[0]):
            cid = int(hand[slot, 0])
            if cid > 0 and NAMES[cid - 1] == force_card:
                a = slot * 5
                if env.is_valid(a):
                    return a, True
                break
    return model, False


def select_info(env):
    o = np.asarray(env.observe())
    m = np.asarray(env.mask())
    task = int(round(float(o[26])))
    pick = int(round(float(o[27])))
    valid = [i for i in range(64) if m[ACT_CHOICE + i] and (ACT_CHOICE + i) < ACT_CONFIRM]
    return task, pick, valid, o, m


def apply_choice(env, picks):
    e = env.clone()
    for i in picks:
        if not e.step(ACT_CHOICE + int(i)):
            return None
    if not e.step(ACT_CONFIRM):
        return None
    return e


def rollout(env, agent, turns, max_steps=120):
    steps = turns_done = 0
    while not env.done and turns_done < turns and steps < max_steps:
        a, _ = policy_action(agent, env)
        if a == ACT_END_TURN:
            turns_done += 1
        if not env.step(a):
            break
        steps += 1
    o = np.asarray(env.observe())
    hp, mh = float(o[0]), max(float(o[1]), 1.0)
    return (3.0 if env.won else (-3.0 if env.lost else 0.0)) + hp / mh


def candidates(task, pick, valid):
    if task == TASK_DISCARD:
        return [c for c in itertools.combinations(valid, max(1, min(pick, 2)))]
    if task == TASK_RETAIN:
        out = [()]
        for k in range(1, max(1, min(pick, 2)) + 1):
            out += list(itertools.combinations(valid, k))
        return out
    return [(v,) for v in valid]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--task", choices=("discard", "retain", "both"), default="both")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="runs/card_select_probe.json")
    ap.add_argument("--save-dir", default=None, help="save obs/mask states + search labels for a choice head")
    a = ap.parse_args()
    dev = torch.device(a.device)
    agent, step = load_agent(Path(a.weights), dev)
    agent.device = dev
    agent.eval()
    results = []
    states, labels = [], []
    for task_name in (("discard", "retain") if a.task == "both" else (a.task,)):
        force = "Survivor" if task_name == "discard" else "Well-Laid Plans"
        deck = starter() if task_name == "discard" else wlp_deck()
        for k in range(a.n):
            env = native.Env()
            env.start_combat(make_scenario(777 + k, deck))
            played = set()
            captured = None
            for _ in range(40):
                if env.done:
                    break
                task, pick, valid, o, m = select_info(env)
                if int(round(float(o[26]))) in (TASK_DISCARD, TASK_RETAIN) and valid and \
                        int(round(float(o[26]))) == (TASK_DISCARD if task_name == "discard" else TASK_RETAIN):
                    # the model's first choice (no force override on this screen)
                    oo = torch.as_tensor(o[None], device=dev)
                    mm = torch.as_tensor(m[None], dtype=torch.bool, device=dev)
                    with torch.no_grad():
                        dist, _ = agent.dist_value(oo, no_unpick(oo, mm))
                    model_a = int(dist.logits.argmax(-1)[0])
                    model_picks = [model_a - ACT_CHOICE] if ACT_CHOICE <= model_a < ACT_CONFIRM else []
                    cand = candidates(task, pick, valid)
                    best, best_score, scores = None, -1e9, []
                    for c in cand:
                        e = apply_choice(env, c)
                        if e is None:
                            continue
                        s = rollout(e, agent, a.turns)
                        scores.append({"picks": list(c), "score": float(s)})
                        if s > best_score:
                            best, best_score = c, s
                    matched = (best == () and not model_picks) or bool(best and model_picks and model_picks[0] in best)
                    captured = {"task": task_name, "pick_count": pick, "valid": valid,
                                "model_picks": model_picks,
                                "best": list(best) if best is not None else None,
                                "match": matched, "cost_states": len(cand)}
                    if a.save_dir:
                        states.append((np.asarray(o, dtype=np.float32), np.asarray(m, dtype=np.uint8)))
                        labels.append({"seed": 777 + k, "task": task_name, "pick_count": pick,
                                       "valid": list(valid), "model_picks": model_picks,
                                       "best": list(best) if best is not None else None, "scores": scores})
                    break
                act, forced = policy_action(agent, env, force, played)
                if forced:
                    played.add(force)
                if not env.step(act):
                    break
            if captured:
                results.append(captured)
    if a.save_dir and states:
        d = Path(a.save_dir); d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "select_states.npz",
                            obs=np.stack([x[0] for x in states]), mask=np.stack([x[1] for x in states]))
        (d / "labels.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in labels), encoding="utf-8")
        print(f"saved {len(states)} states to {d}")
    out = {"screens": len(results), "match": sum(1 for r in results if r["match"]) / max(len(results), 1),
           "cost_states_mean": float(np.mean([r["cost_states"] for r in results])) if results else 0,
           "rows": results}
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1, ensure_ascii=False))
    for r in results[:20]:
        print(f"  {r['task']:<8} pick {r['pick_count']} valid {len(r['valid'])} model {r['model_picks']} "
              f"best {r['best']} match {r['match']} cost {r['cost_states']}")
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
