"""Paired per-seed evaluation of one checkpoint or a probability-average ensemble.

    python examples/silent_a20/eval.py --weights runs/silent_a20_3m_hp40/milestones/w0003M.pt \
        --name 3M --ascensions 20 --modes greedy --seeds 1000 --out runs/eval_3m_1k

The seed table is fixed by ``--seed-base`` and ``--seeds``: seed i is ``run_seed(seed_base, i)``.  A 200-run
monitoring evaluation is the first 200 entries of the same table, so it is a strict subset of a 1,000-run decision
evaluation (the chunk size only changes batching).  Each slot runs exactly one seeded run; episodes a slot starts after
an early finish are ignored.

``--weights a,b,c`` averages the action probabilities (and values) of the checkpoints: each agent keeps its own
``RunningNorm``.  The primary mode is greedy; sampled is secondary and uses a fixed torch seed.

Writes ``<out>/eval_seeds.jsonl`` (one row per model/asc/mode/seed) and ``<out>/meta.json``; pair two files with
``tools/paired_eval.py``.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "bindings"))

from agent import EmbedAgent, no_unpick, token_keep  # noqa: E402
from sts_rl import RewardConfig, StsVecEnv  # noqa: E402
from sts_rl.seeds import run_seed, seed_string  # noqa: E402


class EnsembleAgent:
    """Probability-average of several checkpoints; every agent keeps its own normalisation buffers."""

    def __init__(self, agents):
        self.agents = agents

    def eval(self):
        for a in self.agents:
            a.eval()
        return self

    @torch.no_grad()
    def dist_value(self, obs, mask, keep=None):
        probs, values = [], []
        for a in self.agents:
            d, v = a.dist_value(obs, mask, keep=keep)
            probs.append(d.probs.float())
            values.append(v.float())
        return torch.distributions.Categorical(probs=torch.stack(probs).mean(0)), torch.stack(values).mean(0)

    @torch.no_grad()
    def value(self, obs, keep=None):
        return torch.stack([a.value(obs, keep=keep).float() for a in self.agents]).mean(0)


def load_agent(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    agent = EmbedAgent(**ck["model"]).to(device)
    agent.load_state_dict(ck["agent"])
    agent.eval()
    return agent, int(ck.get("steps", ck.get("step", 0)))


@torch.no_grad()
def evaluate(agent, name, step, ascensions, modes, seeds, chunk, device, amp, compact, out_path, torch_seed,
             max_steps):
    f = open(out_path, "w", encoding="utf-8")
    written = 0
    for asc in ascensions:
        for mode in modes:
            torch.manual_seed(torch_seed)
            for start in range(0, len(seeds), chunk):
                part = seeds[start:start + chunk]
                env = StsVecEnv(n=len(part), ascension=asc, characters="silent", max_steps=max_steps,
                                reward=RewardConfig(), stats=None, archive=None)
                obs, info = env.reset_seeds(part)
                seen = set()
                while len(seen) < len(part):
                    o = torch.as_tensor(np.asarray(obs), device=device)
                    m = no_unpick(o, torch.as_tensor(np.asarray(info["mask"]), dtype=torch.bool, device=device))
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(amp and device.type == "cuda")):
                        dist, _ = agent.dist_value(o, m, keep=token_keep(obs) if compact else None)
                    act = dist.logits.argmax(-1) if mode == "greedy" else dist.sample()
                    obs, _, _, _, info = env.step(act.cpu().numpy())
                    for ep in info["episodes"]:
                        slot = int(ep["slot"])
                        if slot in seen:
                            continue
                        seen.add(slot)
                        seed = int(ep["seed"])
                        if seed != part[slot]:
                            raise RuntimeError(f"slot {slot}: env seed {seed} != requested {part[slot]}")
                        path = ep.get("path") or []
                        fight_turns = [int(f.get("turns") or 0) for f in path if f.get("fought")]
                        picked = sum(1 for o in ep.get("card_offers", ()) if o.get("picked") is not None)
                        offers = len(ep.get("card_offers", ()))
                        row = {"step": int(step), "asc": int(asc), "mode": mode, "model": name,
                               "seed": seed, "seed_string": seed_string(seed),
                               "floor": int(ep["floor"]), "won": bool(ep["won"]), "act": int(ep["act"]),
                               "return": float(ep.get("return", 0.0)),
                               "length": int(ep.get("length", ep.get("steps", 0))),
                               "truncated": bool(ep.get("truncated", False)),
                               "turns_total": int(sum(fight_turns)),
                               "turns_max": int(max(fight_turns) if fight_turns else 0),
                               "fights": len(fight_turns),
                               "upgrades": len(ep.get("upgrades", ())),
                               "deck": len(ep.get("deck", ())),
                               "relics": len(ep.get("relics", ())),
                               "picked": picked, "offers": offers,
                               "skip": (1.0 - picked / offers) if offers else None,
                               "prismatic": any("Prismatic" in str(r) for r in ep.get("relics", ())),
                               "death": ep.get("death")}
                        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                        written += 1
                print(f"{name} A{asc} {mode:8s} {start + len(part):5d}/{len(seeds)} seeds", flush=True)
    f.close()
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="one weights.pt, or comma-separated for a probability ensemble")
    ap.add_argument("--name", default=None, help="model name in the JSONL; default: file stem or ensembleK")
    ap.add_argument("--ascensions", default="20", help="comma-separated, e.g. 20 or 0,20")
    ap.add_argument("--modes", default="greedy,sampled", help="comma-separated: greedy,sampled")
    ap.add_argument("--seeds", type=int, default=1000)
    ap.add_argument("--seed-base", type=int, default=777)
    ap.add_argument("--seed-file", default=None,
                    help="explicit seed list (one unsigned 64-bit integer per line, # comments, or a JSON list); "
                         "overrides --seed-base/--seeds. Use this to evaluate the B/D full-run seed sets.")
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--out", default="runs/eval")
    ap.add_argument("--step", type=int, default=None, help="step recorded in the rows (default: checkpoint step)")
    ap.add_argument("--torch-seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-compact", action="store_true")
    a = ap.parse_args()

    paths = [Path(x.strip()) for x in a.weights.split(",") if x.strip()]
    if not paths:
        ap.error("--weights is empty")
    for p in paths:
        if not p.is_file():
            ap.error(f"missing weights: {p}")
    device = torch.device(a.device)
    agents, steps = [], []
    for p in paths:
        ag, st = load_agent(p, device)
        agents.append(ag)
        steps.append(st)
    agent = agents[0] if len(agents) == 1 else EnsembleAgent(agents)
    agent.eval()
    step = a.step if a.step is not None else max(steps)
    name = a.name or (f"ensemble{len(agents)}" if len(agents) > 1 else paths[0].stem)
    ascensions = [int(x) for x in a.ascensions.split(",") if x.strip()]
    modes = [x.strip() for x in a.modes.split(",") if x.strip()]
    if not modes or any(m not in ("greedy", "sampled") for m in modes):
        ap.error("--modes must be greedy and/or sampled")
    if a.chunk <= 0:
        ap.error("--chunk must be positive")
    seed_file = Path(a.seed_file).resolve() if a.seed_file else None
    if seed_file is not None:
        if not seed_file.is_file():
            ap.error(f"--seed-file: no such file: {seed_file}")
        raw = seed_file.read_bytes()
        text = raw.decode("utf-8")
        if text.lstrip().startswith("["):
            seeds = [int(x) for x in json.loads(text)]
        else:
            seeds = []
            for n, line in enumerate(text.splitlines(), 1):
                line = line.split("#", 1)[0].strip()
                if not line:
                    continue
                try:
                    seeds.append(int(line))
                except ValueError as e:
                    ap.error(f"--seed-file: {seed_file}:{n}: not an integer seed: {line!r}")
        bad = [s for s in seeds if not 0 <= s <= (1 << 64) - 1]
        if bad:
            ap.error(f"--seed-file: {len(bad)} seed(s) outside 0..2^64-1, first {bad[0]}")
        if not seeds:
            ap.error(f"--seed-file: no seeds: {seed_file}")
        seed_meta = {"path": str(seed_file), "count": len(seeds),
                     "sha256": hashlib.sha256(raw).hexdigest()}
    else:
        if a.seeds <= 0:
            ap.error("--seeds must be positive")
        seeds = [run_seed(a.seed_base, i) for i in range(a.seeds)]
        seed_meta = {"seed_base": a.seed_base, "count": len(seeds)}

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"weights": [str(p) for p in paths], "name": name, "step": step, "ascensions": ascensions,
            "modes": modes, "seeds": len(seeds), "seed_base": (None if seed_file is not None else a.seed_base), "chunk": a.chunk,
            "seed_file": seed_meta, "torch_seed": a.torch_seed, "max_steps": a.max_steps,
            "compact": not a.no_compact, "amp": not a.no_amp,
            "first_seed": seed_string(seeds[0]), "last_seed": seed_string(seeds[-1])}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    written = evaluate(agent, name, step, ascensions, modes, seeds, a.chunk, device, not a.no_amp,
                       not a.no_compact, out / "eval_seeds.jsonl", a.torch_seed, a.max_steps)
    print(f"wrote {written} rows to {out / 'eval_seeds.jsonl'} ({name}, seeds {meta['first_seed']}..{meta['last_seed']})")


if __name__ == "__main__":
    main()
