"""Play a checkpoint on fixed seeds and keep every run file.

    python tools/record_runs.py --weights runs/v2_reward2_a20_20m/weights.pt \
        --seeds-file ../data/sts_human/fullrun_seeds_heldout.txt --runs 64 \
        --out runs/play_2026-12-21 --mode greedy

Unlike ``examples/silent_a20/play.py`` this loads the model shape from the checkpoint itself
(``ck["model"]``), so any v2 / v2.1 checkpoint works without matching ``config.json``.  Every
finished run is written to ``<out>/runs/*.json`` (replayable with ``python -m sts_rl.replay``)
and summarised in ``<out>/episodes.jsonl``; ``<out>/stats.json`` keeps the aggregate RunStats.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "examples" / "silent_a20"))
sys.path.insert(0, str(ROOT / "bindings"))

from agent import EmbedAgent, no_unpick, token_keep  # noqa: E402
from sts_rl import RewardConfig, RunArchive, RunStats, StsVecEnv  # noqa: E402
from sts_rl.seeds import seed_string  # noqa: E402


def load_agent(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    agent = EmbedAgent(**ck["model"]).to(device)
    agent.load_state_dict(ck["agent"])
    agent.eval()
    return agent, int(ck.get("steps", ck.get("step", 0))), int(ck.get("ascension", 20))


def read_seeds(path, limit):
    seeds = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            seeds.append(int(line))
        if len(seeds) >= limit:
            break
    return seeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--seeds-file", required=True)
    ap.add_argument("--runs", type=int, default=64, help="episodes to finish (capped by the seed file)")
    ap.add_argument("--n", type=int, default=64, help="parallel envs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=("greedy", "sampled"), default="greedy")
    ap.add_argument("--ascension", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--no-compact", action="store_true")
    ap.add_argument("--torch-seed", type=int, default=0)
    a = ap.parse_args()

    dev = torch.device(a.device)
    agent, step, ck_asc = load_agent(Path(a.weights), dev)
    asc = ck_asc if a.ascension is None else a.ascension
    seeds = read_seeds(a.seeds_file, a.runs)
    if not seeds:
        raise SystemExit("no seeds")
    n = min(a.n, len(seeds))

    out = Path(a.out)
    sha = hashlib.sha256(Path(a.weights).read_bytes()).hexdigest()
    stats = RunStats()
    archive = RunArchive(out, keep_top=1000, keep_floor=1000, sample_rate=1.0,
                         meta={"weights": str(a.weights), "weights_sha256": sha, "mode": a.mode,
                               "ascension": asc, "step": step})
    env = StsVecEnv(n=n, ascension=asc, characters="silent", max_steps=a.max_steps,
                    reward=RewardConfig(), stats=stats, archive=archive)
    obs, info = env.reset_seeds(seeds[:n])
    env.set_seed_pool(seeds[n:])
    torch.manual_seed(a.torch_seed)

    done, t0, last = 0, time.perf_counter(), 0.0
    while done < len(seeds):
        o = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=dev)
        m = no_unpick(o, torch.as_tensor(np.asarray(info["mask"]), dtype=torch.bool, device=dev))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16,
                                            enabled=(a.amp and dev.type == "cuda")):
            keep = None if a.no_compact else token_keep(obs)
            dist, _ = agent.dist_value(o, m, keep=keep)
            act = dist.logits.argmax(-1) if a.mode == "greedy" else dist.sample()
        obs, _, _, _, info = env.step(act.cpu().numpy())
        done += len(info["episodes"])
        now = time.perf_counter()
        if now - last > 10:
            last = now
            print(f"{done:>5d}/{len(seeds)} runs  floor {stats.sum['floor'] / max(stats.runs, 1):.1f}  "
                  f"win {stats.wins}/{stats.runs}  {env.total_steps / (now - t0):,.0f} steps/s", flush=True)
    archive.close()

    (out / "stats.json").write_text(json.dumps({
        "runs": stats.runs, "wins": stats.wins, "mean_floor": stats.sum["floor"] / max(stats.runs, 1),
        "mean_deck": stats.sum["deck_size"] / max(stats.runs, 1),
        "mean_upgrades": stats.sum["upgrades"] / max(stats.runs, 1),
        "offers": stats.offers, "skips": stats.skips,
        "death_floor": dict(sorted(stats.death_floor.items())),
        "death_act": dict(sorted(stats.death_act.items())),
        "death_cause": stats.death_cause.most_common(30),
        "end_floor": dict(sorted(stats.end_floor.items())),
        "final_deck": stats.final_deck.most_common(),
        "picked": stats.picked.most_common(),
        "rooms": dict(sorted(stats.rooms.items())),
    }, indent=1, ensure_ascii=False))
    print(json.dumps({"runs": stats.runs, "wins": stats.wins,
                      "mean_floor": stats.sum["floor"] / max(stats.runs, 1),
                      "mean_upgrades": stats.sum["upgrades"] / max(stats.runs, 1),
                      "skip_rate": stats.skips / max(stats.offers, 1)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
