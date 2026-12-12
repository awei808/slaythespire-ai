"""Expand a checkpoint for the extra card facts, keeping the old function exactly at step 0.

    python tools/expand_card_extra.py --old runs/.../weights.pt --extra card_facts_extra_v1.npy \
        --out runs/.../weights_cardfacts.pt --check

The new fact columns are appended inside each card vector (after the native facts, before the card embedding).
Every first layer that consumes a card vector gets extra input columns that start at zero, so the expanded model
computes exactly the old logits and values until training moves those columns. `--check` runs both models on a
short rollout and asserts the outputs match.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]
sys.path.insert(0, str(ROOT / "examples" / "silent_a20"))
sys.path.insert(0, str(ROOT / "bindings"))

from agent import EmbedAgent, no_unpick  # noqa: E402
from sts_rl import StsVecEnv  # noqa: E402
from sts_rl.seeds import run_seed  # noqa: E402

# name -> insert offset is F_old (inside a card vector) or 4+F_old (choice row, after the 4 kind columns).
CARD_LAYERS = ("pile_row.0.weight", "hand_row.0.weight", "choice_row.0.weight", "attn.query.weight",
               "attn.key.weight", "attn.val.weight", "attn.score.0.weight")


def expand_state(old_sd, new_sd, f_old, k, card_vec):
    out = dict(new_sd)                                  # keep the new facts buffers and everything unchanged
    inserted = []
    for key, val in old_sd.items():
        if key.endswith("facts"):
            continue                                    # the new model builds its own buffer
        if key not in new_sd:
            raise KeyError(f"old key not in new model: {key}")
        new = new_sd[key]
        if new.shape == val.shape:
            out[key] = val
            continue
        if key.endswith(CARD_LAYERS):
            off = f_old
            if key.endswith("choice_row.0.weight"):
                off = 4 + f_old
            if new.shape != (val.shape[0], val.shape[1] + k):
                raise ValueError(f"{key}: {val.shape} -> {new.shape}, expected +{k} at {off}")
            w = torch.zeros_like(new)
            w[:, :off] = val[:, :off]
            w[:, off + k:] = val[:, off:]
            out[key] = w
            inserted.append((key, off))
        elif key.endswith("flat_proj.weight"):
            card_old = f_old + card_vec
            base = val.shape[1] - 4 * card_old
            if new.shape != (val.shape[0], val.shape[1] + 4 * k):
                raise ValueError(f"{key}: {val.shape} -> {new.shape}, expected +{4 * k}")
            w = torch.zeros_like(new)
            w[:, :base] = val[:, :base]
            for j in range(4):
                so = base + j * card_old
                sn = base + j * (card_old + k)
                w[:, sn:sn + f_old] = val[:, so:so + f_old]
                w[:, sn + f_old + k:sn + card_old + k] = val[:, so + f_old:so + card_old]
            out[key] = w
            inserted.append((key, f"nightmares +{4 * k}"))
        else:
            raise ValueError(f"{key}: unhandled shape change {val.shape} -> {new.shape}")
    return out, inserted


def check(old, new, device, seeds=(0, 1, 2, 3, 4, 5, 6, 7)):
    env = StsVecEnv(n=len(seeds), ascension=20, characters="silent", max_steps=5000)
    obs, info = env.reset_seeds([run_seed(777, s) for s in seeds])
    worst = 0.0
    old.eval(), new.eval()
    with torch.no_grad():
        for _ in range(80):
            o = torch.as_tensor(np.asarray(obs), device=device)
            m = no_unpick(o, torch.as_tensor(np.asarray(info["mask"]), dtype=torch.bool, device=device))
            d1, v1 = old.dist_value(o, m)
            d2, v2 = new.dist_value(o, m)
            worst = max(worst, float((d1.logits - d2.logits).abs().max()), float((v1 - v2).abs().max()))
            obs, _, _, _, info = env.step(d1.logits.argmax(-1).cpu().numpy())
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--extra", required=True, help="card_facts_extra_v1.npy (name relative to examples/silent_a20)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    ck = torch.load(a.old, map_location="cpu", weights_only=True)
    old_cfg = dict(ck["model"])
    new_cfg = dict(old_cfg, card_extra=a.extra)
    old = EmbedAgent(**old_cfg)
    old.load_state_dict(ck["agent"])
    old.eval()
    new = EmbedAgent(**new_cfg)
    f_old = int(old.pi_enc.facts.shape[1])
    card_vec = int(old.pi_enc.card.weight.shape[1])
    k = int(new.pi_enc.facts.shape[1]) - f_old
    sd, inserted = expand_state(ck["agent"], new.state_dict(), f_old, k, card_vec)
    new.load_state_dict(sd)
    new.eval()
    print(f"expanded {len(inserted)} tensors with {k} extra fact columns (native {f_old}, card vec {card_vec})")
    for key, off in inserted:
        print(f"  {key}: {off}")
    if a.check:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        old, new = old.to(dev), new.to(dev)
        worst = check(old, new, dev)
        print(f"max |old-new| over 80 steps x 8 envs: {worst:.3e}")
        if worst > 1e-4:
            raise SystemExit("expansion does not reproduce the old function")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": new_cfg, "agent": new.state_dict(), "steps": ck.get("steps", ck.get("step")),
                "training": ck.get("training")}, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
