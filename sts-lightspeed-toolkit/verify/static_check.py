"""The static path of the model (``dist_value_static``) gives the eager path's output.

    python verify/static_check.py

States come from the archived runs under runs/ (re-simulated). Random batches are run through ``dist_value`` (dense and
with the batch's token counts) and through ``dist_value_static`` with the counts rounded up the ladder (``quantize``, as
the trainer does): the masked logits and the values of valid actions have to agree, in eval and train mode, in fp32 and
under bf16 autocast. A layout that is too short has to change the output (so a check with too few slots would fail).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bindings"))
sys.path.insert(0, str(ROOT / "examples" / "silent_a20"))
from sts_rl import native  # noqa: E402

from agent import EmbedAgent, no_unpick, quantize, token_keep  # noqa: E402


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

    def run(idx, keep, static, amp, train):
        agent.train(train)
        o = torch.as_tensor(obs[idx], device=device)
        m = no_unpick(o, torch.as_tensor(masks[idx], device=device))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            if static:
                logits, v = agent.dist_value_static(o, m, keep)
                return torch.log_softmax(logits, -1), v      # dist_value hands out the normalised logits
            d, v = agent.dist_value(o, m, keep=keep)
            return d.logits, v

    def diff(a, b, valid):
        """The largest difference over the valid actions of a batch, in log-probs and in values. The invalid actions are
        -1e9 in both and carry no meaning: the static path scores every slot and masks afterwards."""
        return max((a[0] - b[0])[valid].abs().max().item(), (a[1] - b[1]).abs().max().item())

    print(f"{len(obs):,} states from the archived runs")
    ok, exact = True, 0.0
    for mode in ("eval", "train"):
        for amp, tol in ((False, 1e-4), (True, 2e-2)):
            worst, layouts = 0.0, set()
            for _ in range(12):
                idx = rng.choice(len(obs), 256, replace=False)
                raw, keep = token_keep(obs[idx]), quantize(token_keep(obs[idx]))
                assert all(q >= r for q, r in zip(keep, raw)), (raw, keep)      # the ladder never drops a filled slot
                valid = torch.as_tensor(masks[idx], device=device)
                a = run(idx, keep, False, amp, mode == "train")
                b = run(idx, keep, True, amp, mode == "train")
                worst = max(worst, diff(a, b, valid))
                layouts.add(keep)
            ok &= worst < tol
            exact = max(exact, worst) if not amp else exact
            print(f"  {mode:5s} mode, {'bf16' if amp else 'fp32'}: largest difference over valid actions' log-probs and "
                  f"values {worst:.2e} (limit {tol:.0e}), {len(layouts)} distinct layouts  {'ok' if worst < tol else 'FAIL'}")

    idx = rng.choice(len(obs), 256, replace=False)
    raw = token_keep(obs[idx])
    short = tuple(max(0, r - 1) for r in raw)         # one slot too few, where the batch fills one
    valid = torch.as_tensor(masks[idx], device=device)
    gap = diff(run(idx, quantize(raw), False, False, False), run(idx, short, True, False, False), valid)
    ok &= gap > 1e3 * max(exact, 1e-12)
    print(f"  a layout one slot short ({short} for {raw}) changes the log-probs by {gap:.2e}, "
          f"{gap / max(exact, 1e-12):.0f}x the static path's rounding  {'ok' if ok else 'FAIL'}")
    print("static check: OK" if ok else "static check: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
