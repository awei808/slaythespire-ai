"""PPO on single fights rebuilt from post-2020-11-30 human A20 runs (see human_fights.py).

    python examples/silent_a20/train_combat.py --steps 5000000 --out runs/silent_a20_combat \
        --load runs/silent_a20_next_3080ti_cards_50m/weights.pt --eval-every 1000000

The policy is the same EmbedAgent as the full-run trainer.  A scenario starts at the human state immediately before
the fight; the episode ends with the fight.  The reward compares the player's hp loss and potion use with the human
record for that fight (human_fights.py), with a win/loss bonus, a small per-step cost and a threshold penalty for
absolute HP lost beyond ``human_hp_loss + --hp-margin`` (default 4).  Evaluation plays every scenario of the split to
an end and reports one fight per scenario, including absolute HP loss and the pass4 fraction by act and encounter.

``--seed`` fixes Python/numpy/torch and the sampler.  ``--stratify act_room`` resamples the training batch each PPO
iteration from the DEFAULT_TARGET act x room distribution (or ``--target-json``), which oversamples elite/boss and
act2-4.  ``--patience``/``--min-delta`` stop on a plateau of validation ``pass4`` and write ``best.pt``; the final
``weights.pt`` remains the last step, so use ``best.pt`` for the gate and merge.
"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCKED_CONFIG = HERE / "config_v21_combat.json"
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


def split_from_file(rows, path):
    """Use the train/val/test run ids recorded in a split file (``splits.<split>.runs``).

    Every row must belong to exactly one split, so the three run sets are checked to be disjoint and to cover all
    runs in ``rows`` (extra runs in the file are allowed, e.g. when rows were filtered before training).
    """
    x = json.load(open(path, encoding="utf-8"))
    sp = x.get("splits", x)
    try:
        sets = {k: {int(r) for r in sp[k]["runs"]} for k in ("train", "val", "test")}
    except (KeyError, TypeError) as e:
        raise SystemExit(f"split file {path}: need splits.train/val/test.runs lists ({e!r})")
    tr, va, te = sets["train"], sets["val"], sets["test"]
    if (tr & va) or (tr & te) or (va & te):
        raise SystemExit(f"split file {path}: train/val/test run sets overlap")
    row_runs = {int(r["run"]) for r in rows}
    missing = row_runs - (tr | va | te)
    if missing:
        raise SystemExit(f"split file {path}: {len(missing)} runs in the data are not in any split "
                         f"(e.g. {sorted(missing)[:5]})")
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


# act x room target.  Room ids follow native.ROOM_NAMES: 3=ELITE, 4=MONSTER, 6=BOSS.
# The mix is 73% act1 and 75% MONSTER; this table deliberately keeps act1 common but lifts
# act2-4 and elite/boss so the policy sees the fights that the full-run eval actually loses.
DEFAULT_TARGET = {
    (1, 4): 0.30, (1, 3): 0.15, (1, 6): 0.08,
    (2, 4): 0.08, (2, 3): 0.08, (2, 6): 0.05,
    (3, 4): 0.06, (3, 3): 0.08, (3, 6): 0.06,
    (4, 3): 0.03, (4, 6): 0.03,
}
ROOM_ID = {3: "ELITE", 4: "MONSTER", 6: "BOSS"}

# source target: human / AI / synthetic fair; used when the expanded mix is source-imbalanced.
DEFAULT_SOURCE_TARGET = {"human": 0.30, "ai": 0.65, "fair": 0.05}


def source_key(r):
    s = str(r.get("source") or "")
    if s == "human":
        return "human"
    if s.startswith("synthetic"):
        return "fair"
    return "ai"


def _label(key):
    if isinstance(key, tuple) and len(key) == 2 and isinstance(key[0], int) and isinstance(key[1], int):
        return f"act{key[0]}/{ROOM_ID.get(key[1], key[1])}"
    return str(key)


class StratifiedSampler:
    """Sample a fixed-size batch from target cells with target proportions.

    Training with ``CombatEnv.install`` every PPO iteration avoids materialising a huge duplicated scenario list:
    the sampler returns ``n`` indices (with replacement) and the native batch starts those fights.  Indices refer to
    the already seed-copied train rows.  ``key`` selects the cell: act x room (default) or source.
    """

    def __init__(self, rows, target, seed=0, key=None):
        self.rng = np.random.default_rng(int(seed))
        self.key = key or (lambda r: (int(r.get("act", 0)), int(r.get("room", 0))))
        groups = {}
        for i, r in enumerate(rows):
            k = self.key(r)
            groups.setdefault(k, []).append(i)
        keys = [k for k in sorted(target) if k in groups]
        missing = [k for k in sorted(target) if k not in groups]
        if not keys:
            raise ValueError("stratify target has no cells present in train rows")
        if missing:
            print("stratify: target cells missing from train, dropping " + ", ".join(map(str, missing)), flush=True)
        p = np.asarray([float(target[k]) for k in keys], np.float64)
        if not np.isfinite(p).all() or (p <= 0).any():
            raise ValueError("stratify target weights must be finite and > 0")
        p /= p.sum()
        self.keys, self.groups, self.p = keys, {k: np.asarray(groups[k], np.int64) for k in keys}, p
        print("stratify target: " + " ".join(f"{_label(k)}={v:.3f}" for k, v in zip(keys, p)), flush=True)
        print("stratify source: " + " ".join(f"{_label(k)}={len(self.groups[k])}" for k in keys), flush=True)

    def sample(self, n):
        counts = self.rng.multinomial(int(n), self.p)
        parts = [self.rng.choice(self.groups[k], size=int(c), replace=True) for k, c in zip(self.keys, counts) if c]
        idx = np.concatenate(parts) if parts else np.empty(0, np.int64)
        self.rng.shuffle(idx)
        if len(idx) != n:
            raise RuntimeError(f"stratified sampler produced {len(idx)} rows, expected {n}")
        return idx


def load_target(path):
    if not path:
        return DEFAULT_TARGET
    x = json.load(open(path, encoding="utf-8"))
    target = {}
    for k, v in x.items():
        if isinstance(v, dict):
            a = int(k)
            for room, w in v.items():
                target[(a, int(room))] = float(w)
        else:
            a, room = (int(z) for z in str(k).split(","))
            target[(a, room)] = float(v)
    return target


def load_source_target(path):
    if not path:
        return dict(DEFAULT_SOURCE_TARGET)
    x = json.load(open(path, encoding="utf-8"))
    return {str(k): float(v) for k, v in x.items()}


@torch.no_grad()
def evaluate(agent, env, device, greedy=True, compact=True, max_iters=0, log=print):
    """Play every scenario in env.scenarios to the end and summarise one fight per scenario.

    The batch has n slots, so a longer scenario list is installed in chunks of n: every slot starts on a different
    scenario of the chunk, and the native env advances a slot to the next scenario when a fight ends.  A fight always
    ends within max_steps, so one chunk needs at most max_steps steps for all of its scenarios to have a result;
    ``max_iters`` can lower that (0 uses max_steps + 8), and scenarios left without a result are reported.
    Repeated fights on the same scenario are dropped, so the summary weights every scenario once.
    """
    if not env.record:
        raise ValueError("evaluate needs a CombatEnv(record=True)")
    env.metrics.clear()
    total = len(env.scenarios)
    n = int(env.v.n)
    cap = int(max_iters) if max_iters and max_iters > 0 else int(env.max_steps) + 8
    covered, steps, fresh = set(), 0, 0
    for start in range(0, total, n):
        chunk = np.arange(start, min(start + n, total), dtype=np.int64)
        env.install(chunk)
        pending = set(int(i) for i in chunk)
        for _ in range(cap):
            obs = env.v.obs.copy()
            o = torch.as_tensor(obs, device=device)
            m = no_unpick(o, torch.as_tensor(env.v.mask, dtype=torch.bool, device=device))
            with autocast(device, True):
                dist, _ = agent.dist_value(o, m, keep=token_keep(obs) if compact else None)
            act = dist.logits.argmax(-1) if greedy else dist.sample()
            env.step(act.cpu().numpy())
            steps += 1
            covered.update(x[0] for x in env.metrics[fresh:])
            fresh = len(env.metrics)
            if pending <= covered:
                break
        missing = pending - covered
        if missing:
            log(f"eval: WARNING chunk {start // n}: {len(missing)}/{len(chunk)} scenarios have no result after "
                f"{cap} steps: {sorted(missing)[:10]}")
    seen, unique = set(), []
    for x in env.metrics:
        if x[0] not in seen:
            seen.add(x[0])
            unique.append(x)
    env.metrics[:] = unique
    missing = sorted(set(range(total)) - seen)
    if missing:
        log(f"eval: WARNING {len(missing)}/{total} scenarios missing from the summary: {missing[:10]}")
    out = env.summary()
    out.update({"scenarios": total, "missing": len(missing), "steps": steps,
                "hp_margin": env.hp_margin, "hp_penalty": env.hp_penalty})
    return out


LEGACY_DEFAULTS = {
    "data": str(HERE.parents[2] / "data" / "sts_human" / "final_2020_11_30" / "fights_silent_a20.jsonl"),
    "split_json": "",
    "out": str(ROOT / "runs" / "silent_a20_combat"),
    "load": "",
    "steps": 5_000_000,
    "n_envs": 2048,
    "rollout": 64,
    "epochs": 3,
    "minibatch": 8192,
    "lr": 1e-4,
    "gamma": 0.99,
    "lam": 0.95,
    "clip": 0.2,
    "ent": 0.005,
    "vf": 0.5,
    "micro": 1024,
    "token_budget": 98304,
    "seed_copies": 2,
    "cost_weight": 1.0,
    "win_bonus": 1.0,
    "potion_weight": 0.2,
    "hp_margin": 4.0,
    "hp_penalty": 1.0,
    "eval_every": 1_000_000,
    "eval_iters": 0,
    "save_every": 1_000_000,
    "seed": 0,
    "stratify": "none",
    "target_json": "",
    "patience": 0,
    "min_delta": 0.0,
    "min_steps": 0,
    "max_hours": 0.0,
}


def load_locked_config(path):
    """Return (flat config dict, metadata) for the locked combat config JSON."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"combat config not found: {path}")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    flat = {}
    for key, value in cfg.items():
        if key in ("data", "training", "reward") and isinstance(value, dict):
            flat.update(value)
        else:
            flat[key] = value
    meta = {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return flat, meta


def resolve_data_path(value):
    if not value:
        return value
    p = Path(value)
    return str((p if p.is_absolute() else ROOT / p).resolve())


def main():
    ap = argparse.ArgumentParser(
        epilog="By default locked parameters/reward/data come from examples/silent_a20/config_v21_combat.json; "
               "pass --config '' to use legacy CLI defaults instead.")
    ap.add_argument("--config", default=None,
                    help=f"locked combat config JSON (default {LOCKED_CONFIG.relative_to(ROOT)}; '' = legacy defaults)")
    ap.add_argument("--data", default=None)
    ap.add_argument("--split-json", default=None,
                    help="use splits.train/val/test.runs from this file instead of the seeded 80/10/10 split")
    ap.add_argument("--out", default=None)
    ap.add_argument("--load", default=None, help="checkpoint to start from (required; the old human default is incompatible)")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--n-envs", type=int, default=None)
    ap.add_argument("--rollout", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--minibatch", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--gamma", type=float, default=None)
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--clip", type=float, default=None)
    ap.add_argument("--ent", type=float, default=None)
    ap.add_argument("--vf", type=float, default=None)
    ap.add_argument("--micro", type=int, default=None)
    ap.add_argument("--token-budget", type=int, default=None)
    ap.add_argument("--seed-copies", type=int, default=None)
    ap.add_argument("--cost-weight", type=float, default=None)
    ap.add_argument("--win-bonus", type=float, default=None)
    ap.add_argument("--potion-weight", type=float, default=None)
    ap.add_argument("--hp-margin", type=float, default=None,
                    help="free absolute HP loss above the human loss before the threshold penalty starts")
    ap.add_argument("--hp-penalty", type=float, default=None,
                    help="reward cost per max-hp fraction of HP lost beyond human_hp_loss + hp_margin")
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--eval-iters", type=int, default=None,
                    help="cap on steps per evaluation chunk (0: max_steps + 8, enough for every fight to end)")
    ap.add_argument("--save-every", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None, help="global random seed (torch/numpy/python and sampler)")
    ap.add_argument("--stratify", choices=("none", "act_room", "source"), default=None,
                    help="resample the training batch each PPO iteration: act_room or source weighted target")
    ap.add_argument("--target-json", default=None,
                    help="optional weight JSON for --stratify (act-room cells or source names); defaults are built in")
    ap.add_argument("--patience", type=int, default=None,
                    help="stop after this many non-improving val pass4 evals (0 disables)")
    ap.add_argument("--min-delta", type=float, default=None,
                    help="minimum val pass4 improvement to reset patience")
    ap.add_argument("--min-steps", type=int, default=None,
                    help="do not early-stop before this many steps")
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg_path = LOCKED_CONFIG if a.config is None else (Path(a.config) if a.config else None)
    cfg_flat, config_meta = ({}, None) if cfg_path is None else load_locked_config(cfg_path)
    for key, value in {**LEGACY_DEFAULTS, **cfg_flat}.items():
        if getattr(a, key) is None:
            setattr(a, key, value)
    a.data = resolve_data_path(a.data)
    a.split_json = resolve_data_path(a.split_json)
    a.target_json = resolve_data_path(a.target_json)
    a.load = resolve_data_path(a.load)
    a.out = resolve_data_path(a.out)
    if not a.load:
        ap.error("--load is required, e.g. runs/silent_a20_next_3080ti_cards_50m/weights.pt")

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    rows = load_scenarios(a.data)
    if a.split_json:
        tr, va, te = split_from_file(rows, a.split_json)
    else:
        tr, va, te = split_runs(rows)
    print(f"scenarios {len(rows)} train {len(tr)} val {len(va)} test {len(te)}"
          f"{' (split ' + a.split_json + ')' if a.split_json else ''}", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    ck = torch.load(a.load, map_location="cpu", weights_only=True)
    agent = EmbedAgent(**ck["model"])
    agent.load_state_dict(ck["agent"])
    agent.to(device)
    print(f"loaded {a.load} step {ck.get('steps', ck.get('step'))}", flush=True)

    eval_rows = va if not a.eval_only else te
    eval_env = CombatEnv(copies(eval_rows, 1), n=512, threads=16, max_steps=200, record=True,
                         cost_weight=a.cost_weight, potion_weight=a.potion_weight, win_bonus=a.win_bonus,
                         hp_margin=a.hp_margin, hp_penalty=a.hp_penalty)
    if a.eval_only:
        ev = evaluate(agent.eval() or agent, eval_env, device, max_iters=a.eval_iters)
        print("eval", json.dumps(ev), flush=True)
        return

    train_rows = copies(tr, a.seed_copies)
    train_env = CombatEnv(train_rows, n=a.n_envs, threads=16, max_steps=200, record=False,
                          cost_weight=a.cost_weight, potion_weight=a.potion_weight, win_bonus=a.win_bonus,
                          hp_margin=a.hp_margin, hp_penalty=a.hp_penalty)
    if a.stratify == "act_room":
        target = load_target(a.target_json)
        strat_key = None
    elif a.stratify == "source":
        target = load_source_target(a.target_json)
        strat_key = source_key
    else:
        target, strat_key = None, None
    sampler = StratifiedSampler(train_rows, target, a.seed, strat_key) if target is not None else None
    T, n = a.rollout, a.n_envs
    ro = Rollout(T, n, device)
    opt = torch.optim.Adam(agent.parameters(), lr=a.lr, eps=1e-5)
    tr_cfg = {"epochs": a.epochs, "minibatch": a.minibatch, "clip": a.clip, "vf": a.vf, "ent": a.ent,
              "lr": a.lr, "gamma": a.gamma, "lam": a.lam,
              "cost_weight": a.cost_weight, "win_bonus": a.win_bonus, "potion_weight": a.potion_weight,
              "hp_margin": a.hp_margin, "hp_penalty": a.hp_penalty,
              "seed": a.seed, "stratify": a.stratify,
              "target": {str(k): float(v) for k, v in (target or {}).items()}}
    (out / "train_config.json").write_text(json.dumps(
        {"config": config_meta, "args": vars(a), "training": tr_cfg}, indent=1))
    logf = open(out / "log.jsonl", "a", buffering=1)
    step, it, t_start = 0, 0, time.perf_counter()
    next_eval, next_save = a.eval_every, a.save_every
    best_score, best_step, stale, stop_early = float("-inf"), 0, 0, False
    try:
        while step < a.steps:
            agent.eval()
            if sampler is not None:
                train_env.install(sampler.sample(n))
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
                row["eval"] = evaluate(agent.eval() or agent, eval_env, device, max_iters=a.eval_iters,
                                       greedy=True)
                print("eval", json.dumps(row["eval"]), flush=True)
                next_eval += a.eval_every
                score = float(row["eval"].get("pass4", 0.0))
                if score > best_score + a.min_delta:
                    best_score, best_step, stale = score, step, 0
                    torch.save({"agent": agent.state_dict(), "steps": step, "model": ck["model"],
                                "training": tr_cfg, "ascension": 20,
                                "eval": {k: row["eval"][k] for k in ("pass4", "hp_loss_abs", "win")}},
                               out / "best.pt")
                else:
                    stale += 1
                row["best_pass4"], row["best_step"] = best_score, best_step
                if a.patience and stale >= a.patience and step >= a.min_steps:
                    stop_early = True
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
            if stop_early:
                print(f"early stop: no val pass4 improvement for {stale} evals "
                      f"(best {best_score:.5f} @ {best_step})", flush=True)
                break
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
