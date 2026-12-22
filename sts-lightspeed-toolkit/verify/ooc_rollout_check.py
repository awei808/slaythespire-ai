"""Regression check for --ooc masks in rollout/PPO: the mask stored in Rollout.mask must be the one the policy
sampled from (OOC-masked), so PPO's recomputed log-probs match the rollout log-probs.

    python verify/ooc_rollout_check.py

Runs one tiny CPU rollout with an OOC spy that masks action 0 on every state with >= 2 legal actions, then checks
that the stored masks reproduce ro.logp for every sampled action.  Before the fix, collect() stored the raw
v.mask instead of the OOC-masked tensor and this recomputation drifted.
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples" / "silent_a20"))
sys.path.insert(0, str(ROOT / "bindings"))

from agent import EmbedAgent  # noqa: E402
from rollout import Rollout, collect  # noqa: E402
from sts_rl import RewardConfig, StsVecEnv  # noqa: E402
from tree import Tree  # noqa: E402


class SpyOOC:
    def __init__(self):
        self.calls = 0
        self.masked = 0

    def apply(self, o, m):
        self.calls += 1
        can = m.sum(dim=1) > 1
        if not bool(can.any()):
            return
        idx = torch.arange(m.shape[1], device=m.device).expand_as(m)
        last = torch.where(m, idx, torch.full_like(idx, -1)).max(dim=1).values
        rows = torch.nonzero(can, as_tuple=False).flatten()
        m[rows, last[rows]] = False
        self.masked += len(rows)


def main():
    device = torch.device("cpu")
    cfg = json.loads((ROOT / "examples" / "silent_a20" / "config_v21_full.json").read_text(encoding="utf-8"))
    torch.manual_seed(0)
    agent = EmbedAgent(**cfg["model"]).to(device).eval()
    n, T = 8, 2
    env = StsVecEnv(n=n, ascension=20, characters="silent", max_steps=5000, reward=RewardConfig(),
                    stats=None, archive=None)
    env.reset(seed=123)
    tree = Tree(n, 1, 16, 0)
    ro = Rollout(T, n, device)
    spy = SpyOOC()
    with torch.no_grad():
        collect(env, tree, agent, ro, amp=False, device=device, compact=False, ooc=spy)
    assert spy.calls == T and spy.masked > 0, (spy.calls, spy.masked)
    with torch.no_grad():
        dist, _ = agent.dist_value(torch.as_tensor(ro.obs.reshape(T * n, -1), device=device),
                                   torch.as_tensor(ro.mask.reshape(T * n, -1), dtype=torch.bool, device=device))
        logp = torch.log_softmax(dist.logits, -1).gather(1, ro.act.reshape(-1, 1)).squeeze(1)
        diff = float((logp - ro.logp.reshape(-1)).abs().max())
    print(f"ooc rollout check: {T} steps x {n} slots, spy masked {spy.masked}, max logp diff {diff:.3g}")
    assert diff < 1e-4, f"stored ro.mask does not match the OOC-masked sampling distribution (diff {diff})"
    print("ooc rollout check: OK")


if __name__ == "__main__":
    main()
