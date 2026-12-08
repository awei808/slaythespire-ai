"""The compact token path of the model (``TokenTransformer.forward`` with ``keep``) gives the dense path's output.

    python verify/compact_check.py

States come from the archived runs under runs/ (re-simulated). Random batches are run whole and with every token group
cut to the batch's longest (``agent.token_keep``): the masked logits and the values have to agree, in eval mode and in
train mode, in fp32 and under bf16 autocast. And a ``keep`` that drops filled slots has to change the output (so the
comparison would catch a wrong cut).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bindings"))
sys.path.insert(0, str(ROOT / "examples" / "silent_a20"))
from sts_rl import N_ACTIONS, native  # noqa: E402

from agent import EmbedAgent, no_unpick, token_keep  # noqa: E402
from graphs import GraphedPolicy  # noqa: E402
from ppo import FIXED_TOKENS  # noqa: E402


def states(limit):
    obs, masks = [], []
    for p in sorted((ROOT / "runs").glob("*/runs/*.json")):
        run = json.loads(p.read_text())
        if run.get("start_cards") or run.get("start_thin") or int(run.get("modifier", 0)) != 0:
            continue
        e = native.Env()
        e.reset(int(run["seed"]), int(run.get("ascension", 0)), bool(run.get("final_act", True)),
                run.get("character", "IRONCLAD"), [], False, int(run.get("modifier", 0)))
        for a in run["actions"]:
            obs.append(e.observe())
            masks.append(e.mask())
            assert e.step(int(a))
        if len(obs) >= limit:
            break
    return np.stack(obs), np.stack(masks).astype(bool)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = json.loads((ROOT / "examples" / "silent_a20" / "config.json").read_text(encoding="utf-8"))
    torch.manual_seed(0)
    agent = EmbedAgent(**cfg["model"]).to(device)
    obs, masks = states(60000)
    rng = np.random.default_rng(0)

    def run(idx, keep=None, amp=False):
        o = torch.as_tensor(obs[idx], device=device)
        m = no_unpick(o, torch.as_tensor(masks[idx], device=device))
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp and device.type == "cuda"):
            d, v = agent.dist_value(o, m, keep=keep)
        return d.logits[m].float(), v.float()

    dense_tokens = FIXED_TOKENS + sum(GraphedPolicy.MAX_KEEP)
    print(f"{len(obs):,} states from the archived runs; tokens the dense path computes per state: {dense_tokens}")
    ok = True
    exact = 0.0
    for mode in ("eval", "train"):
        agent.train(mode == "train")
        for amp, tol in ((False, 1e-4), (True, 2e-2)):
            worst, tokens, n = 0.0, 0.0, 0
            for _ in range(16):
                idx = rng.choice(len(obs), 256, replace=False)
                keep = token_keep(obs[idx])
                a, b = run(idx), run(idx, keep=keep, amp=amp)
                worst = max(worst, (a[0] - b[0]).abs().max().item(), (a[1] - b[1]).abs().max().item())
                tokens, n = tokens + FIXED_TOKENS + sum(keep), n + 1
            ok &= worst < tol
            exact = max(exact, worst) if not amp else exact
            print(f"  {mode:5s} mode, {'bf16' if amp else 'fp32'}: largest difference over valid actions' log-probs and "
                  f"values {worst:.2e} (limit {tol:.0e}); tokens per batch {tokens / n:.1f}  {'ok' if worst < tol else 'FAIL'}")

    agent.eval()
    off, rows, width = native.OBS_LAYOUT["hand"]
    has_hand = (obs[:, off:off + rows * width].reshape(-1, rows, width)[..., 0] > 0).any(1)
    a_idx = rng.choice(np.flatnonzero(has_hand), 256, replace=False)
    e_idx = rng.choice(np.flatnonzero(~has_hand), 256, replace=False)
    wrong = tuple(token_keep(obs[e_idx]))
    a, b = run(a_idx), run(a_idx, keep=wrong)
    gap = (a[0] - b[0]).abs().max().item()
    ok &= gap > 1e3 * max(exact, 1e-12)      # a fresh network's output barely moves, but this is far past rounding
    print(f"  a cut from states with nothing in hand ({wrong}) applied to states with a hand: log-probs move by {gap:.2e}, "
          f"{gap / max(exact, 1e-12):.0f}x the exact path's rounding  {'ok' if gap > 1e3 * max(exact, 1e-12) else 'FAIL'}")
    print("compact check: OK" if ok else "compact check: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
