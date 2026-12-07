"""PPO on single fights rebuilt from human A20 wins (see human_fights.py).

    python examples/silent_a20/train_combat.py --steps 5000000 --out runs/silent_a20_combat \
        --load runs/silent_a20_human/weights.pt --eval-every 1000000

The policy is the same EmbedAgent as the full-run trainer.  A scenario starts at the human state immediately before
the fight; the episode ends with the fight.  The reward compares the player's hp loss and potion use with the human
record for that fight (human_fights.py), with a win/loss bonus and a small per-step cost.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "bindings"))

from agent import EmbedAgent, no_unpick, token_keep  # noqa: E402
from combat_env import CombatEnv, load_scenarios  # noqa: E402
from ppo import update  # noqa: E402
from rollout import Rollout, autocast, returns  # noqa: E402
from sts_rl import OBS_SIZE  # noqa: E402


def split_runs(rows, seed=0):
    runs = sorted({int(r["run"]) for r in rows})
    random.Random(seed).shuffle(runs)
    n = len(runs)
    a, b = int(n * 0.8), int(n * 0.9)
    tr, va, te = set(runs[:a]), set(runs[a:b]), set(runs[b:])
    return ([r for r in rows if int(r["run"]) in tr],
            [r for r in rows if int(r["run"]) in va],
            [r for r in rows if int(r["run"]) in te])


def copies(rows, n):
    if n <= 1:
        return rows
    out = []
    for k in range(n):
        for r in rows:
            x = dict(r)
            x["seed"] = (int(x["seed"]) ^ (0x9E3779B97F4A7C15 * (k + 1))) & ((1 << 64) - 1)
            out.append(x)
    return out


@torch.no_grad()
def evaluate(agent, env, device, iters=30, greedy=True, compact=True):
    env.metrics.clear()
    for _ in range(iters):
        obs = env.v.obs.copy()
        o = torch.as_tensor(obs, device=device)
        m = no_unpick(o, torch.as_tensor(env.v.mask, dtype=torch.bool, device=device))
        with autocast(device, True):
            dist, _ = agent.dist_value(o, m, keep=token_keep(obs) if compact else None)
        act = dist.logits.argmax(-1) if greedy else dist.sample()
        env.step(act.cpu().numpy())
    return env.summary()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE.parents[2] / "data" / "sts_human" / "fights_a20.jsonl"))
    ap.add_argument("--out", default=str(HERE.parents[1] / "runs" / "silent_a20_combat"))
    ap.add_argument("--load", default=str(HERE.parents[1] / "runs" / "silent_a20_human" / "weights.pt"))
    ap.add_argument("--steps", type=int, default=5_000_000)
    ap.add_argument("--n-envs", type=int, default=2048)
    ap.add_argument("--rollout", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.005)
    ap.add_argument("--vf", type=float, default=0.5)
    ap.add_argument("--micro", type=int, default=1024)
    ap.add_argument("--token-budget", type=int, default=98304)
    ap.add_argument("--seed-copies", type=int, default=2)
    ap.add_argument("--cost-weight", type=float, default=1.0)
    ap.add_argument("--win-bonus", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=1_000_000)
    ap.add_argument("--eval-iters", type=int, default=30)
    ap.add_argument("--save-every", type=int, default=1_000_000)
    ap.add_argument("--max-hours", type=float, default=0.0)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    rows = load_scenarios(a.data)
    tr, va, te = split_runs(rows)
    print(f"scenarios {len(rows)} train {len(tr)} val {len(va)} test {len(te)}", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    ck = torch.load(a.load, map_location="cpu", weights_only=True)
    agent = EmbedAgent(**ck["model"])
    agent.load_state_dict(ck["agent"])
    agent.to(device)
    print(f"loaded {a.load} step {ck.get('steps', ck.get('step'))}", flush=True)

    eval_rows = va if not a.eval_only else te
    eval_env = CombatEnv(copies(eval_rows, 1), n=512, threads=16, max_steps=200, record=True,
                         cost_weight=a.cost_weight, win_bonus=a.win_bonus)
    if a.eval_only:
        print("eval", evaluate(agent.eval() or agent, eval_env, device, iters=60, greedy=True), flush=True)
        return

    train_env = CombatEnv(copies(tr, a.seed_copies), n=a.n_envs, threads=16, max_steps=200, record=False,
                          cost_weight=a.cost_weight, win_bonus=a.win_bonus)
    T, n = a.rollout, a.n_envs
    ro = Rollout(T, n, device)
    opt = torch.optim.Adam(agent.parameters(), lr=a.lr, eps=1e-5)
    tr_cfg = {"epochs": a.epochs, "minibatch": a.minibatch, "clip": a.clip, "vf": a.vf, "ent": a.ent}
    logf = open(out / "log.jsonl", "a", buffering=1)
    step, it, t_start = 0, 0, time.perf_counter()
    next_eval, next_save = a.eval_every, a.save_every
    try:
        while step < a.steps:
            agent.eval()
            t0 = time.perf_counter()
            with torch.no_grad():
                for t in range(T):
                    obs = train_env.v.obs.copy()
                    o = torch.as_tensor(obs, device=device)
                    m = no_unpick(o, torch.as_tensor(train_env.v.mask, dtype=torch.bool, device=device))
                    with autocast(device, True):
                        dist, v = agent.dist_value(o, m, keep=token_keep(obs))
                    act = dist.sample()
                    ro.logp[t], ro.v[t], ro.act[t] = dist.log_prob(act), v.float(), act
                    ro.obs[t], ro.mask[t] = obs, train_env.v.mask.copy()
                    rew, term, trunc, _ = train_env.step(act.cpu().numpy())
                    ro.rew[t] = torch.as_tensor(rew, device=device)
                    ro.term[t], ro.trunc[t] = torch.as_tensor(term, device=device), torch.as_tensor(trunc, device=device)
                    if trunc.any():
                        i = torch.as_tensor(np.flatnonzero(trunc), device=device)
                        with autocast(device, True):
                            ro.trunc_v[t, i] = agent.value(torch.as_tensor(train_env.v.final_obs[np.flatnonzero(trunc)], device=device),
                                                           keep=token_keep(train_env.v.final_obs[np.flatnonzero(trunc)])).float()
                obs = train_env.v.obs.copy()
                with autocast(device, True):
                    v_last = agent.value(torch.as_tensor(obs, device=device), keep=token_keep(obs)).float()
            adv, vt, _ = returns(ro, v_last, 1, a.gamma, a.lam, 1.0)
            t1 = time.perf_counter()
            agent.train()
            while True:
                try:
                    m = update(agent, opt, ro, adv, vt, tr_cfg, a.micro, True, device, compact=True,
                               budget=a.token_budget, graphs=None)
                    break
                except torch.cuda.OutOfMemoryError:
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    a.micro = max(a.micro // 2, 64)
                    print(f"OOM: micro -> {a.micro}", flush=True)
            for t in range(T):
                agent.norm.update(torch.as_tensor(ro.obs[t], device=device))
            step += T * n
            it += 1
            row = {"step": step, "it": it, "sps": T * n / (time.perf_counter() - t0),
                   "rollout_s": t1 - t0, "update_s": time.perf_counter() - t1,
                   "micro": a.micro, "tokens": m[5], "micro_min": int(m[6]),
                   "pg": m[0], "vl": m[1], "ent": m[2], "kl": m[3], "clipfrac": m[4],
                   "rew": float(ro.rew.mean()), "win": float(train_env.v.won.mean())}
            if step >= next_eval:
                row["eval"] = evaluate(agent.eval() or agent, eval_env, device, iters=a.eval_iters, greedy=True)
                next_eval += a.eval_every
            logf.write(json.dumps(row) + "\n")
            if step >= next_save:
                torch.save({"agent": agent.state_dict(), "steps": step, "model": ck["model"],
                            "training": tr_cfg, "ascension": 20}, out / "weights.pt")
                torch.save({"agent": agent.state_dict(), "steps": step, "model": ck["model"],
                            "training": tr_cfg, "ascension": 20}, out / f"w{step // 1000:04d}k.pt")
                torch.save({"agent": agent.state_dict(), "opt": opt.state_dict(), "step": step,
                            "ascension": 20}, out / "train_state.pt")
                next_save += a.save_every
            print(json.dumps({k: row[k] for k in row if k != "eval"}), flush=True)
            if (out / "STOP").is_file():
                (out / "STOP").unlink()
                print("STOP found: stopping with everything saved", flush=True)
                break
            if a.max_hours and time.perf_counter() - t_start > a.max_hours * 3600:
                print("time limit", flush=True)
                break
    finally:
        torch.save({"agent": agent.state_dict(), "steps": step, "model": ck["model"],
                    "training": tr_cfg, "ascension": 20}, out / "weights.pt")
        torch.save({"agent": agent.state_dict(), "opt": opt.state_dict(), "step": step,
                    "ascension": 20}, out / "train_state.pt")


if __name__ == "__main__":
    main()
