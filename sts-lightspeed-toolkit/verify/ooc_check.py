"""Checks of the out-of-combat masks on real screens (campfire and card reward).

    python verify/ooc_check.py [--steps 2000]

Plays random legal actions in 64 A20 Silent runs until a REST or REWARDS screen appears, applies ``ooc.OOC`` and checks
that REST is masked when SMITH is available at healthy HP and that a card reward is reduced to the BC top choice.
Needs no model and no training run; uses runs/human_bc_final/card.pt.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples" / "silent_a20"))
sys.path.insert(0, str(ROOT / "bindings"))

from agent import no_unpick  # noqa: E402
from ooc import ACT_CHOOSE, K_CARD, K_SKIP, OOC, SCREEN_REST, SCREEN_REWARDS, CardPrior  # noqa: E402
from sts_rl import RewardConfig, RunStats, StsVecEnv  # noqa: E402

N = 64
HP_THRESHOLD = 0.5
REST_ACTION, SMITH_ACTION = ACT_CHOOSE, ACT_CHOOSE + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bc", default=str(ROOT / "runs" / "human_bc_final" / "card.pt"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    device = torch.device(a.device)
    ooc = OOC(hp_threshold=HP_THRESHOLD, card_prior=CardPrior(a.bc, device, top=1))
    env = StsVecEnv(n=N, ascension=20, characters="silent", max_steps=5000,
                    reward=RewardConfig(), stats=RunStats(), archive=None)
    obs, info = env.reset(seed=123)
    rng = np.random.default_rng(0)
    rest_seen = rest_forced = reward_seen = reward_masked = reward_skip = 0
    sample_bc = None
    for _ in range(a.steps):
        o = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=device)
        raw = torch.as_tensor(np.asarray(info["mask"]), dtype=torch.bool, device=device)
        m = no_unpick(o, raw.clone())
        ooc.apply(o, m)
        g = o[:, :32]
        screen = g[:, 6].round().long()
        hp = g[:, 0] / g[:, 1].clamp(min=1)

        rest = torch.nonzero((screen == SCREEN_REST) & (hp >= HP_THRESHOLD) & raw[:, SMITH_ACTION],
                             as_tuple=False).flatten()
        for i in rest.tolist():
            assert not bool(m[i, REST_ACTION]), f"REST not masked at {i}: {m[i, ACT_CHOOSE:ACT_CHOOSE + 8]}"
            assert bool(m[i, SMITH_ACTION]), f"SMITH lost at {i}"
            rest_seen += 1
        if len(rest):
            rest_forced += len(rest)

        rew = torch.nonzero(screen == SCREEN_REWARDS, as_tuple=False).flatten()
        for i in rew.tolist():
            ch = o[i, 322:322 + 64 * 6].reshape(64, 6).detach().cpu().numpy()
            kind = ch[:, 0].astype(int)
            good = ch[:, 5] > 0
            ci = np.flatnonzero((kind == K_CARD) & good)
            if len(ci) != 3:
                continue
            reward_seen += 1
            left = sum(bool(m[i, ACT_CHOOSE + int(j)]) for j in ci)
            assert left <= 1, f"card reward {i} kept {left} card actions: {ci}"
            assert bool(m[i].any()), f"card reward {i} has no legal action left"
            reward_masked += 1
            if left == 0:
                reward_skip += 1
            else:
                si = np.flatnonzero((kind == K_SKIP) & good)
                if len(si):
                    assert not bool(m[i, ACT_CHOOSE + int(si[0])]), f"card reward {i} kept skip next to a BC card"
            if sample_bc is None:
                sample_bc = (ch[ci, 1].astype(int).tolist(), [int(j) for j in ci], left)

        acts = np.array([rng.choice(np.flatnonzero(m[i].detach().cpu().numpy())) for i in range(N)], np.int32)
        obs, _, _, _, info = env.step(acts)

    print(f"campfire: {rest_seen} healthy SMITH screens, REST masked in all {rest_forced}")
    print(f"card reward: {reward_seen} three-card screens; {reward_masked - reward_skip} kept one card, "
          f"{reward_skip} followed the BC skip")
    if sample_bc:
        print(f"sample reward card ids {sample_bc[0]} at choice rows {sample_bc[1]}, kept {sample_bc[2]}")
    assert rest_seen > 0, "no campfire check reached; raise --steps"
    assert reward_seen > 0, "no card reward check reached; raise --steps"
    print("ooc check: OK")


if __name__ == "__main__":
    main()
