"""Pilot: 1-ply search for low-damage wins on low-human-HP-loss fight scenes.

    python examples/silent_a20/lowdamage_search.py --weights runs/.../best.pt --scenarios 20 --top-k 3 --turns 2

For every low-human-HP-loss scene (``human_hp_loss <= max_hp_loss``) the search keeps the model's top-k legal actions,
clones the simulator for each, rolls the clone out with the frozen greedy policy for ``turns`` turns, and plays the
best-scoring action.  The output is one row per scene: human HP loss, search HP loss, win, and whether the search kept
the +4 gate.  This is the step-2 pilot: cost per scene and how often the search finds a low-damage win.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "bindings"))

from agent import ACT_END_TURN, no_unpick  # noqa: E402
from eval import load_agent  # noqa: E402
from sts_rl import native  # noqa: E402


def scenario_of(row):
    return {"seed": int(row["seed"]), "ascension": 20, "modifier": 0, "floor": int(row.get("floor", 1)),
            "act": int(row.get("act", 1)), "hp": int(row["hp"]), "max_hp": int(row["max_hp"]),
            "gold": int(row.get("gold", 0)), "character": "SILENT", "room": int(row["room"]),
            "encounter": int(row["encounter"]), "deck": row["deck"], "relics": row["relics"],
            "potions": row.get("potions") or []}


def model_action(agent, env, device):
    o = torch.as_tensor(np.asarray(env.observe())[None], device=device)
    m = no_unpick(o, torch.as_tensor(np.asarray(env.mask())[None], dtype=torch.bool, device=device))
    with torch.no_grad():
        d, _ = agent.dist_value(o, m)
    return int(d.logits.argmax(-1)[0]), d.logits[0].cpu().numpy(), np.asarray(env.mask())


def rollout(env, agent, device, turns, max_steps=60):
    done_turns = steps = 0
    while not env.done and done_turns < turns and steps < max_steps:
        a, _, _ = model_action(agent, env, device)
        if a == ACT_END_TURN:
            done_turns += 1
        if not env.step(a):
            break
        steps += 1
    o = np.asarray(env.observe())
    hp, mh = float(o[0]), max(float(o[1]), 1.0)
    return (3.0 if env.won else (-3.0 if env.lost else 0.0)) + hp / mh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default=str(ROOT.parent / "data" / "sts_human" / "final_2020_11_30" / "fights_silent_a20.jsonl"))
    ap.add_argument("--scenarios", type=int, default=20)
    ap.add_argument("--max-hp-loss", type=float, default=5.0)
    ap.add_argument("--max-act", type=int, default=0, help="only scenes in acts <= this (0 = all)")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--turns", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="runs/lowdamage_pilot.jsonl")
    a = ap.parse_args()
    dev = torch.device(a.device)
    agent, step = load_agent(Path(a.weights), dev)
    agent.eval()
    rows = []
    for line in open(a.data, encoding="utf-8"):
        r = json.loads(line)
        if 0.0 <= float(r.get("human_hp_loss", 1e9)) <= a.max_hp_loss and                 (not a.max_act or int(r.get("act", 1)) <= a.max_act):
            rows.append(r)
    rows.sort(key=lambda r: float(r["human_hp_loss"]))
    rows = rows[:a.scenarios]
    print(f"loaded {a.weights} step {step}; {len(rows)} low-damage scenes", flush=True)
    out = []
    for i, row in enumerate(rows):
        env = native.Env()
        env.start_combat(scenario_of(row))
        steps = 0
        chosen = []
        trace = []
        while not env.done and steps < 120:
            _, logits, mask = model_action(agent, env, dev)
            legal = np.flatnonzero(mask).tolist()
            legal.sort(key=lambda x: -float(logits[x]))
            cand = legal[:max(1, a.top_k)]
            if ACT_END_TURN in legal and ACT_END_TURN not in cand:
                cand.append(ACT_END_TURN)
            best, best_score = cand[0], -1e9
            cand_scores = []
            for c in cand:
                e = env.clone()
                if not e.step(int(c)):
                    continue
                s = rollout(e, agent, dev, a.turns)
                cand_scores.append([int(c), float(s)])
                if s > best_score:
                    best, best_score = int(c), s
            trace.append(cand_scores)
            if not env.step(best):
                break
            chosen.append(int(best))
            steps += 1
        o = np.asarray(env.observe())
        hp_left, mh = float(o[0]), max(float(o[1]), 1.0)
        hp_loss = max(0.0, mh - hp_left)
        found = (env.won or env.lost) and env.won and hp_loss <= float(row["human_hp_loss"]) + 4.0
        rec = {"run": int(row["run"]), "floor": int(row["floor"]), "act": int(row["act"]), "room": int(row["room"]),
               "encounter": int(row["encounter"]), "human_hp_loss": float(row["human_hp_loss"]),
               "search_hp_loss": hp_loss, "won": bool(env.won), "lost": bool(env.lost),
               "found_gate": bool(found), "steps": steps,
               "scenario": scenario_of(row), "actions": chosen, "candidates": trace}
        out.append(rec)
        print(f"{i + 1:3d}/{len(rows)} floor {rec['floor']:2d} human {rec['human_hp_loss']:4.1f} "
              f"search {hp_loss:4.1f} won {rec['won']} gate {rec['found_gate']}", flush=True)
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    n = len(out)
    print(f"wrote {n} rows to {a.out}; gate {sum(1 for r in out if r['found_gate'])}/{n}; "
          f"mean human {np.mean([r['human_hp_loss'] for r in out]):.2f} search "
          f"{np.mean([r['search_hp_loss'] for r in out]):.2f}")


if __name__ == "__main__":
    main()
