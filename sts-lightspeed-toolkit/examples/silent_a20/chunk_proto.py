"""Non-training prototype for multi-action execution: how long are the deterministic action chunks?

    python examples/silent_a20/chunk_proto.py --weights runs/.../weights.pt --seeds 20 --max-steps 2000

An open-loop multi-action plan can only cover a stretch in which no new information arrives: no draw, no shuffle, no
enemy death, no potion choice, no discard choice.  This script runs the current greedy policy, classifies every action
and closes a chunk whenever such an event happens or the turn ends.  The chunk-length distribution is the upper bound
on what a sequence head could usefully emit per forward pass.
"""
import argparse
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "bindings"))

from agent import ACT_CHOICE, ACT_DISCARD, ACT_END_TURN, ACT_POTION, N_TARGETS, block, no_unpick  # noqa: E402
from eval import load_agent  # noqa: E402
from sts_rl import StsVecEnv, native  # noqa: E402
from sts_rl.seeds import run_seed  # noqa: E402

FACTS = np.asarray(native.CARD_FACTS)


def ids(rows):
    return rows[..., 0]


def counts(o):
    o = o.unsqueeze(0) if o.dim() == 1 else o
    hand = ids(block(o, "hand"))
    draw = ids(block(o, "draw"))
    disc = ids(block(o, "discard"))
    mons = ids(block(o, "monsters"))
    return int((hand > 0).sum()), int((draw > 0).sum()), int((disc > 0).sum()), int((mons > 0).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed-base", type=int, default=777)
    ap.add_argument("--out", default="runs/chunk_proto.json")
    a = ap.parse_args()
    dev = torch.device(a.device)
    agent, step = load_agent(Path(a.weights), dev)
    agent.eval()
    env = StsVecEnv(n=a.seeds, ascension=20, characters="silent", max_steps=a.max_steps)
    obs, info = env.reset_seeds([run_seed(a.seed_base, i) for i in range(a.seeds)])
    chunk = np.zeros(a.seeds, np.int64)
    chunks = []
    plays_per_turn = []
    turn_plays = np.zeros(a.seeds, np.int64)
    reasons = Counter()
    actions = Counter()
    steps = 0
    while steps < a.max_steps:
        steps += 1
        o = torch.as_tensor(np.asarray(obs), device=dev)
        m = no_unpick(o, torch.as_tensor(np.asarray(info["mask"]), dtype=torch.bool, device=dev))
        with torch.no_grad():
            dist, _ = agent.dist_value(o, m)
        act = dist.logits.argmax(-1).cpu().numpy()
        before = [counts(o[i]) for i in range(len(act))]
        in_battle = o[:, 7].cpu().numpy() > 0
        obs, _, _, _, info = env.step(act)
        after_o = torch.as_tensor(np.asarray(obs), device=dev)
        after = [counts(after_o[i]) for i in range(len(act))]
        for i, x in enumerate(act):
            ai = int(x)
            if not in_battle[i]:
                chunk[i] = 0
                continue
            if ai < ACT_POTION:                       # a card play
                slot = ai // N_TARGETS
                h = block(o[i:i + 1], "hand")[0]
                card = int(h[slot, 0]) if slot < h.shape[0] else 0
                up = int(h[slot, 1]) if slot < h.shape[0] else 0
                f = FACTS[min(up, 1), max(card - 1, 0)] if card > 0 else None
                drew = after[i][1] < before[i][1]
                shuffled = after[i][2] < before[i][2] and after[i][1] > 0
                died = after[i][3] < before[i][3]
                disc_choice = bool(f is not None and f[27] > 0)       # discard column
                draw_effect = bool(f is not None and f[21] > 0)       # draw column
                unknown = drew or shuffled or died or disc_choice or draw_effect
                chunk[i] += 1
                turn_plays[i] += 1
                actions["play"] += 1
                if unknown:
                    chunks.append(int(chunk[i]))
                    chunk[i] = 0
                    if drew or draw_effect:
                        reasons["draw"] += 1
                    elif shuffled:
                        reasons["shuffle"] += 1
                    elif died:
                        reasons["death"] += 1
                    elif disc_choice:
                        reasons["discard_choice"] += 1
            elif ai < ACT_DISCARD:                     # potion
                actions["potion"] += 1
                if chunk[i]:
                    chunks.append(int(chunk[i]))
                chunk[i] = 0
                reasons["potion"] += 1
            elif ai == ACT_END_TURN:
                actions["end_turn"] += 1
                if chunk[i]:
                    chunks.append(int(chunk[i]))
                chunk[i] = 0
                plays_per_turn.append(int(turn_plays[i]))
                turn_plays[i] = 0
                reasons["turn"] += 1
            elif ai >= ACT_CHOICE:
                actions["choice"] += 1
                if chunk[i]:
                    chunks.append(int(chunk[i]))
                chunk[i] = 0
                reasons["choice"] += 1
    if chunk.any():
        chunks.extend(int(x) for x in chunk[chunk > 0])
    out = {
        "weights": str(a.weights), "checkpoint_step": step, "seeds": a.seeds, "steps": steps,
        "actions": dict(actions), "stop_reasons": dict(reasons),
        "chunks": len(chunks), "chunk_mean": st.mean(chunks) if chunks else 0,
        "chunk_median": st.median(chunks) if chunks else 0,
        "chunk_p90": sorted(chunks)[int(0.9 * len(chunks))] if chunks else 0,
        "chunk_max": max(chunks) if chunks else 0,
        "chunk_ge2": sum(1 for x in chunks if x >= 2) / max(len(chunks), 1),
        "chunk_ge3": sum(1 for x in chunks if x >= 3) / max(len(chunks), 1),
        "plays_per_turn_mean": st.mean(plays_per_turn) if plays_per_turn else 0,
        "plays_per_turn_max": max(plays_per_turn) if plays_per_turn else 0,
    }
    print(json.dumps(out, indent=1, ensure_ascii=False))
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
