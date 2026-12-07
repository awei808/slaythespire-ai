"""Play with the full-run policy out of combat and a separately trained combat policy in battle.

    python examples/silent_a20/play_hybrid.py --weights runs/silent_a20_human/weights.pt \
        --combat-weights runs/silent_a20_combat/weights.pt --ascension 20 --runs 100

Both checkpoints must have the same model architecture.  The switch is the observation's in-battle flag, so map,
rewards, shops, events and card choices use the full-run policy; fights use the combat policy.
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

G_IN_BATTLE = 7


class Hybrid:
    def __init__(self, full, battle, combat_from_floor=0, combat_until_floor=999):
        self.full, self.battle = full, battle
        self.combat_from_floor, self.combat_until_floor = combat_from_floor, combat_until_floor

    def eval(self):
        self.full.eval(); self.battle.eval()
        return self

    @torch.no_grad()
    def dist_value(self, obs, mask):
        floor = obs[:, 3]
        battle = (obs[:, G_IN_BATTLE] > 0) & (floor >= self.combat_from_floor) & (floor <= self.combat_until_floor)
        logits = torch.empty(obs.shape[0], mask.shape[1], device=obs.device)
        value = torch.empty(obs.shape[0], device=obs.device)
        for sel, agent in ((battle, self.battle), (~battle, self.full)):
            if sel.any():
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=obs.is_cuda):
                    d, v = agent.dist_value(obs[sel], mask[sel])
                logits[sel], value[sel] = d.logits.float(), v.float()
        return torch.distributions.Categorical(logits=logits), value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/hybrid_eval")
    ap.add_argument("--weights", default=str(HERE.parents[1] / "runs" / "silent_a20_human" / "weights.pt"))
    ap.add_argument("--combat-weights", default=str(HERE.parents[1] / "runs" / "silent_a20_combat" / "weights.pt"))
    ap.add_argument("--ascension", type=int, default=20)
    ap.add_argument("--combat-from-floor", type=int, default=0)
    ap.add_argument("--combat-until-floor", type=int, default=999)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    cfg = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    def load(path):
        ck = torch.load(path, map_location=a.device if hasattr(a, "device") else "cuda", weights_only=True)
        m = EmbedAgent(**ck.get("model", cfg["model"])).to("cuda")
        m.load_state_dict(ck["agent"])
        return m.eval()
    agent = Hybrid(load(a.weights), load(a.combat_weights), a.combat_from_floor, a.combat_until_floor)
    stats = RunStats()
    archive = RunArchive(a.out, keep_top=20, meta={"model": f"silent_a{a.ascension}", "ascension": a.ascension,
                                                   "seed": a.seed})
    env = StsVecEnv(n=a.n, ascension=a.ascension, characters=cfg["character"], max_steps=cfg["max_steps"],
                    reward=RewardConfig(win=1.0, floor=0.01), stats=stats, archive=archive)
    obs, info = env.reset(seed=a.seed)
    t0, last = time.perf_counter(), 0.0
    while stats.runs < a.runs:
        o = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device="cuda")
        m = no_unpick(o, torch.as_tensor(np.asarray(info["mask"]), dtype=torch.bool, device="cuda"))
        act = agent.dist_value(o, m)[0].sample().cpu().numpy()
        obs, _, _, _, info = env.step(act)
        now = time.perf_counter()
        if now - last > 10:
            last = now
            print(f"{stats.runs:>6d} runs  floor {stats.mean('floor'):.1f}  win {stats.win_rate:.1%}  "
                  f"{env.total_steps / (now - t0):,.0f} steps/s", flush=True)
    archive.close()
    print(stats.summary())


if __name__ == "__main__":
    main()
