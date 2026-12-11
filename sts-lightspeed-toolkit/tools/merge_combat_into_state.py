"""Merge a combat-tuned agent into a full-run train_state, keeping the full-run optimizer (Adam) and step count.

    python tools/merge_combat_into_state.py \
        --train-state runs/silent_a20_next_3080ti_cards_50m/train_state.pt \
        --combat-weights runs/silent_a20_combat_ai_500k/weights.pt \
        --out runs/silent_a20_next_3080ti_cards_50m_combat_merge

Only ``agent`` is replaced, with the exact tensors of the combat weights. ``opt`` (and ``opt_w`` when present),
``step``, ``resets``, ``ascension``, ``modifier`` and any seed-pool state are copied unchanged, so train.py --resume
continues the full run at the same step with the combat policy and the full-run Adam moments. That is the intended
warm start: the moments describe the full-run parameters (which the combat weights are close to), not a fresh
optimizer; the checkpoint is usable by train.py --resume as long as the model config and every parameter shape match.

The tool refuses to write an unusable checkpoint: model configs, state-dict keys and tensor shapes must match exactly,
and the kept optimizer state is checked against a fresh EmbedAgent of that config. A mismatch is reported with the
missing/extra keys and shape differences (exit code 2). The source files are never modified.

Writes into --out: train_state.pt (--resume), weights.pt (play.py/eval.py convenience), merge_meta.json (marker with
source paths, hashes and the checks that passed).
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "bindings"))
sys.path.insert(0, str(HERE / "examples" / "silent_a20"))
from agent import EmbedAgent  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_ckpt(path: Path, what: str) -> dict:
    if not path.is_file():
        sys.exit(f"{what}: no such file: {path}")
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:   # noqa: BLE001 - report the file, keep the traceback's message
        sys.exit(f"{what}: cannot load {path}: {e}")
    if not isinstance(ck, dict):
        sys.exit(f"{what}: {path} is not a checkpoint dict")
    return ck


def model_config(train_state: dict, train_state_path: Path, combat: dict) -> dict:
    """The one model config all sources agree on: train_state, sibling weights.pt, train_config.json, combat weights."""
    found = []

    def add(source, cfg):
        if isinstance(cfg, dict) and cfg:
            found.append((source, cfg))

    add("train_state", train_state.get("model"))
    sibling = train_state_path.parent / "weights.pt"
    if sibling.is_file():
        try:
            add(str(sibling), torch.load(sibling, map_location="cpu", weights_only=True).get("model"))
        except Exception as e:   # noqa: BLE001 - only a source of metadata
            print(f"warning: could not read {sibling} for the model config: {e}", file=sys.stderr)
    tcfg = train_state_path.parent / "train_config.json"
    if tcfg.is_file():
        try:
            add(str(tcfg), json.loads(tcfg.read_text(encoding="utf-8")).get("model"))
        except Exception as e:   # noqa: BLE001
            print(f"warning: could not read {tcfg} for the model config: {e}", file=sys.stderr)
    add("combat weights", combat.get("model"))
    if not found:
        sys.exit("no model config found in the train_state, its run directory or the combat weights; cannot verify shapes")
    ref_name, ref = found[0]
    for name, cfg in found[1:]:
        if cfg != ref:
            sys.exit(f"model config mismatch: {ref_name} says {ref}, {name} says {cfg}")
    return ref


def state_diff(full: dict, combat: dict):
    """(missing in combat, extra in combat, shape mismatches), all sorted for a stable report."""
    missing = sorted(set(full) - set(combat))
    extra = sorted(set(combat) - set(full))
    shapes = [(k, tuple(full[k].shape), tuple(combat[k].shape))
              for k in sorted(set(full) & set(combat)) if full[k].shape != combat[k].shape]
    return missing, extra, shapes


def check_opt(name: str, opt, params) -> dict:
    """The kept optimizer state must refer to the same parameter list: every present state tensor has the parameter's
    shape and index. Adam state is created lazily, so a parameter without state is allowed; an empty state is not."""
    groups = opt.get("param_groups")
    state = opt.get("state")
    if not isinstance(groups, list) or not groups or not isinstance(state, dict):
        sys.exit(f"{name}: not an optimizer state dict")
    flat = []
    for g in groups:
        flat.extend(int(i) for i in g.get("params", []))
    if sorted(flat) != list(range(len(params))):
        sys.exit(f"{name}: param_groups cover {len(flat)} indices, but the model has {len(params)} parameters; "
                 "the optimizer belongs to a different architecture")
    bad = []
    for idx, st in state.items():
        i = int(idx)
        if not 0 <= i < len(params):
            bad.append(f"state index {i} out of range")
            continue
        for key in ("exp_avg", "exp_avg_sq"):
            if key in st and tuple(st[key].shape) != tuple(params[i].shape):
                bad.append(f"param {i}: {key} {tuple(st[key].shape)} != parameter {tuple(params[i].shape)}")
    if bad:
        sys.exit(f"{name}: optimizer state does not match the model:\n  " + "\n  ".join(bad[:12]))
    if not state:
        sys.exit(f"{name}: optimizer has no state tensors; nothing would be preserved")
    lr = groups[0].get("lr")
    return {"state_tensors": len(state), "param_groups": len(groups), "params": len(flat),
            "lr": None if lr is None else float(lr)}


def out_dir(path: Path, force: bool):
    if path.exists():
        if not path.is_dir():
            sys.exit(f"--out exists and is not a directory: {path}")
        if any(path.iterdir()) and not force:
            sys.exit(f"--out is not empty: {path} (pass --force to write into it)")
    else:
        path.mkdir(parents=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-state", default=str(HERE / "runs" / "silent_a20_next_3080ti_cards_50m" / "train_state.pt"),
                    help="full-run train_state.pt (agent + opt + step) to keep")
    ap.add_argument("--combat-weights", required=True, help="combat run's weights.pt (the replacement agent)")
    ap.add_argument("--out", required=True, help="new directory for train_state.pt, weights.pt and merge_meta.json")
    ap.add_argument("--force", action="store_true", help="write into a non-empty --out")
    a = ap.parse_args()

    ts_path, cw_path, out = Path(a.train_state).resolve(), Path(a.combat_weights).resolve(), Path(a.out).resolve()
    if (out / "train_state.pt") == ts_path:
        sys.exit("--out would overwrite the source train_state.pt; choose a new directory")
    if out == cw_path.parent and (out / "weights.pt") == cw_path:
        sys.exit("--out would overwrite the source combat weights.pt; choose a new directory")
    ts, cw = load_ckpt(ts_path, "train_state"), load_ckpt(cw_path, "combat weights")
    for key, ck in (("agent", ts), ("agent", cw), ("opt", ts)):
        if key not in ck:
            sys.exit(f"{ts_path if ck is ts else cw_path}: missing '{key}'")
    full, combat = ts["agent"], cw["agent"]
    if not isinstance(full, dict) or not isinstance(combat, dict):
        sys.exit("agent must be a state dict")
    cfg = model_config(ts, ts_path, cw)

    missing, extra, shapes = state_diff(full, combat)
    if missing or extra or shapes:
        print(f"state dict mismatch: full-run agent {len(full)} tensors, combat agent {len(combat)} tensors", file=sys.stderr)
        if missing:
            print(f"  missing in the combat weights ({len(missing)}): " + ", ".join(missing[:20])
                  + (" ..." if len(missing) > 20 else ""), file=sys.stderr)
        if extra:
            print(f"  extra in the combat weights ({len(extra)}): " + ", ".join(extra[:20])
                  + (" ..." if len(extra) > 20 else ""), file=sys.stderr)
        for k, a_shape, b_shape in shapes[:20]:
            print(f"  shape {k}: full run {a_shape} vs combat {b_shape}", file=sys.stderr)
        if len(shapes) > 20:
            print(f"  ... and {len(shapes) - 20} more shape mismatches", file=sys.stderr)
        print("Refusing to write: train.py --resume loads agent and opt with strict shapes; a partial merge would be "
              "unusable. The combat checkpoint must come from the same model/observation version as the full run.",
              file=sys.stderr)
        return 2

    model = EmbedAgent(**cfg)
    model_sd = model.state_dict()
    m_missing = sorted(set(full) - set(model_sd))
    m_extra = sorted(set(model_sd) - set(full))
    m_shapes = [(k, tuple(full[k].shape), tuple(model_sd[k].shape))
                for k in sorted(set(full) & set(model_sd)) if full[k].shape != model_sd[k].shape]
    if m_missing or m_extra or m_shapes:
        print(f"the model config builds a different state dict than the train_state: {len(model_sd)} vs {len(full)} "
              "tensors", file=sys.stderr)
        if m_missing:
            print("  only in the train_state: " + ", ".join(m_missing[:20]), file=sys.stderr)
        if m_extra:
            print("  only in the model config: " + ", ".join(m_extra[:20]), file=sys.stderr)
        for k, a_shape, b_shape in m_shapes[:20]:
            print(f"  shape {k}: train_state {a_shape} vs model config {b_shape}", file=sys.stderr)
        sys.exit("the model config and the train_state disagree; refusing to write")
    params = list(model.parameters())
    opt_info = check_opt("opt", ts["opt"], params)
    opt_w = ts.get("opt_w")
    opt_w_info = check_opt("opt_w", opt_w, list(model.w.parameters())) if opt_w is not None else None

    out_dir(out, a.force)
    merged = dict(ts)                                  # step, resets, ascension, modifier, seed_state, ...
    merged["agent"] = {k: v.detach().clone() for k, v in combat.items()}
    torch.save(merged, out / "train_state.pt")

    # weights.pt is not needed by --resume, but play.py/eval.py expect one in a run directory. Its training metadata
    # comes from the full run's weights.pt when that exists; the numbers themselves are the combat agent.
    training = {}
    sibling = ts_path.parent / "weights.pt"
    if sibling.is_file():
        try:
            training = torch.load(sibling, map_location="cpu", weights_only=True).get("training") or {}
        except Exception:   # noqa: BLE001 - metadata only
            training = {}
    if not training:
        training = cw.get("training") or {}
    torch.save({"agent": merged["agent"], "steps": int(ts.get("step", 0)), "model": cfg, "training": training,
                "ascension": ts.get("ascension"), "modifier": ts.get("modifier")}, out / "weights.pt")

    # Read the written file back and check the tensors actually on disk, not the in-memory copies.
    written = torch.load(out / "train_state.pt", map_location="cpu", weights_only=True)
    bad = [k for k in combat if k not in written["agent"] or not torch.equal(written["agent"][k], combat[k])]
    if bad:
        sys.exit(f"verification failed: {len(bad)} agent tensor(s) differ from the combat weights, first {bad[:5]}")
    if any(k not in written["agent"] for k in full):
        sys.exit("verification failed: the written agent lost a key of the full-run agent")
    if written.get("opt") is None or not written["opt"].get("state"):
        sys.exit("verification failed: the written train_state has no optimizer state")
    for key in ("step", "resets", "ascension", "modifier", "opt_w", "seed_state", "seed_file"):
        if key in ts and key not in written:
            sys.exit(f"verification failed: the written train_state lost '{key}'")

    n_params = sum(p.numel() for p in params)
    meta = {"tool": "tools/merge_combat_into_state.py", "created": datetime.now(timezone.utc).isoformat(),
            "train_state": str(ts_path), "combat_weights": str(cw_path), "out": str(out),
            "step": int(ts.get("step", 0)), "resets": ts.get("resets"), "ascension": ts.get("ascension"),
            "modifier": ts.get("modifier"), "model": cfg,
            "agent_tensors": len(merged["agent"]), "parameters": int(n_params),
            "optimizer": opt_info, "optimizer_w": opt_w_info,
            "sha256": {"train_state": sha256(ts_path), "combat_weights": sha256(cw_path),
                       "train_state_out": sha256(out / "train_state.pt")},
            "checks": ["model config identical across sources", "agent keys and shapes identical",
                       "every written agent tensor equals the combat weights", "optimizer state matches the parameter list"],
            "notes": "agent from the combat weights; opt/opt_w, step, resets, ascension, modifier and seed-pool state "
                     "kept from the full-run train_state. The Adam moments are the full run's, describing the "
                     "parameters before the swap (the intended warm start), not the combat run's optimizer."}
    (out / "merge_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    print(f"merged {len(merged['agent'])} agent tensors ({n_params / 1e6:.2f}M parameters), all equal to {cw_path.name}")
    print(f"optimizer kept from the full run: Adam state for {opt_info['state_tensors']} parameter tensors, lr "
          f"{opt_info['lr']}" + (f"; opt_w state for {opt_w_info['state_tensors']} tensors" if opt_w_info else ""))
    print(f"step {meta['step']:,}, resets {meta['resets']}, ascension {meta['ascension']}")
    print(f"wrote {out / 'train_state.pt'}")
    print(f"wrote {out / 'weights.pt'}")
    print(f"wrote {out / 'merge_meta.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
