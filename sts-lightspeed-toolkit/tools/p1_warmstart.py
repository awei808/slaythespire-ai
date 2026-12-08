"""Warm-start a P1 (action-fact observation) run from a pre-P1 checkpoint.

    python tools/p1_warmstart.py --state runs/amd_checkpoints_hp40/0060M_60030976/train_state.pt \
        --out runs/p1_warmstart_60m

P1 appends the 200-float action block and widens ``PlayHead.score[0]`` by four inputs. Every other parameter is
unchanged, so the old policy can be carried over exactly: ``norm.mean``/``norm.var`` are padded (0 / 1), the score
columns for the new facts start at zero, and the Adam moments for that one weight are padded with zeros. At step 0 the
converted policy is numerically the old policy; the action facts only enter once training updates those columns.

Writes ``<out>/weights.pt`` and ``<out>/train_state.pt`` (both usable by ``--resume``/``eval.py``), plus the model config.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "examples" / "silent_a20"))
from agent import EmbedAgent  # noqa: E402


def pad(v, n, value):
    out = torch.full((n,), value, dtype=v.dtype, device=v.device)
    out[: v.numel()] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True, help="pre-P1 train_state.pt (agent + opt + step)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(HERE / "examples" / "silent_a20" / "config.json"))
    a = ap.parse_args()

    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    ck = torch.load(a.state, map_location="cpu", weights_only=True)
    old, old_opt = ck["agent"], ck["opt"]
    model = EmbedAgent(**cfg["model"])
    new = model.state_dict()

    names = [n for n, _ in model.named_parameters()]
    shapes = {n: tuple(p.shape) for n, p in model.named_parameters()}
    params = list(model.parameters())
    converted = {}
    for k, v in old.items():
        if k == "norm.mean":
            converted[k] = pad(v, new[k].numel(), 0.0)
        elif k == "norm.var":
            converted[k] = pad(v, new[k].numel(), 1.0)
        elif k == "play.score.0.weight":
            w = torch.zeros_like(new[k])
            w[:, : v.shape[1]] = v
            converted[k] = w
        else:
            assert v.shape == new[k].shape, (k, v.shape, new[k].shape)
            converted[k] = v
    missing = [k for k in new if k not in converted]
    assert not missing, missing

    opt_state = {}
    grown = 0
    for i, st in old_opt["state"].items():
        name = names[i]
        st = dict(st)
        for key in ("exp_avg", "exp_avg_sq"):
            if key in st and tuple(st[key].shape) != shapes[name]:
                g = torch.zeros(shapes[name], dtype=st[key].dtype)
                g[:, : st[key].shape[1]] = st[key]
                st[key] = g
                grown += 1
        opt_state[i] = st
    opt = {"state": opt_state, "param_groups": old_opt["param_groups"]}
    for g in opt["param_groups"]:
        for i in g["params"]:
            assert 0 <= i < len(params), i

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a.config, out / "config.json")
    torch.save({"agent": converted, "model": cfg["model"], "steps": ck["step"]}, out / "weights.pt")
    torch.save({"agent": converted, "opt": opt, "step": ck["step"], "resets": ck.get("resets", 0),
                "ascension": ck.get("ascension", 20)}, out / "train_state.pt")
    print(f"wrote {out}/weights.pt and train_state.pt at step {ck['step']:,}; "
          f"padded {grown} optimizer tensors, {len(converted)} state entries")


if __name__ == "__main__":
    main()
