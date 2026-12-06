"""Play the Silent A20 agent and keep its runs.

    python examples/silent_a20/play.py --runs 200 --out runs/silent_a20

Without weights.pt this plays a freshly initialised model, which is only useful as a smoke test.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sts_rl import RewardConfig, RunArchive, RunStats, StsVecEnv  # noqa: E402

from agent import EmbedAgent, no_unpick  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/silent_a20")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", action="store_true", default=True)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    cfg = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    agent = EmbedAgent(**cfg["model"]).to(a.device)
    w = HERE / "weights.pt"
    if w.is_file():
        agent.load_state_dict(torch.load(w, map_location=a.device, weights_only=True)["agent"])
    agent.eval()

    stats = RunStats()
    archive = RunArchive(a.out, keep_top=20, meta={"model": "silent_a20", "seed": a.seed})
    env = StsVecEnv(n=a.n, ascension=cfg["ascension"], characters=cfg["character"], max_steps=cfg["max_steps"],
                    reward=RewardConfig(win=1.0, floor=0.01), stats=stats, archive=archive)
    obs, info = env.reset(seed=a.seed)
    t0, last = time.perf_counter(), 0.0
    while stats.runs < a.runs:
        o = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=a.device)
        m = no_unpick(o, torch.as_tensor(np.asarray(info["mask"]), dtype=torch.bool, device=a.device))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(a.amp and a.device == "cuda")):
            act = agent.dist_value(o, m)[0].sample().cpu().numpy()
        obs, _, _, _, info = env.step(act)
        now = time.perf_counter()
        if now - last > 10:
            last = now
            print(f"{stats.runs:>6d} runs  floor {stats.mean('floor'):.1f}  win {stats.win_rate:.1%}  "
                  f"{env.total_steps / (now - t0):,.0f} steps/s", flush=True)
    archive.close()
    print(stats.summary())
    best = archive.best("floor")
    if best:
        print(f"best run: floor {best[0][0]}\n  python -m sts_rl.replay {best[0][1]} --log")


if __name__ == "__main__":
    main()
