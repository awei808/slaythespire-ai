#!/usr/bin/env python3
"""Build the human-fight auxiliary dataset for EmbedAgent's combat heads.

    python tools/build_combat_aux_data.py \
        --fights ../data/sts_human/final_2020_11_30/fights_silent_a20.jsonl \
        --out ../data/sts_human/final_2020_11_30/combat_aux_human_v21.npz

For every post-2020-11-30 human fight scenario the script starts the fight with the
simulator (``native.Env.start_combat``), records the first-turn observation and mask,
and computes two public-information targets:

* ``dmg_target``: incoming visible attack damage minus current block, as a fraction of max HP
  (``combat_aux.incoming_damage_target``);
* ``post_target``: human reference HP fraction after the fight, computed from the scenario
  row as ``clip((hp - human_hp_loss) / max_hp, 0, 1)``.

The output is intentionally not tracked in git (data/ is ignored); keep the meta JSON
next to it for provenance.  ``train.py`` loads it through ``--combat-aux-data``.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "bindings"))
sys.path.insert(0, str(ROOT / "examples" / "silent_a20"))

from combat_aux import incoming_damage_target  # noqa: E402
from sts_rl import native  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fights", default=str(ROOT.parent / "data" / "sts_human" / "final_2020_11_30"
                                            / "fights_silent_a20.jsonl"))
    ap.add_argument("--out", default=str(ROOT.parent / "data" / "sts_human" / "final_2020_11_30"
                                         / "combat_aux_human_v21.npz"))
    ap.add_argument("--max-rows", type=int, default=0, help="debug: stop after N rows (0 = all)")
    a = ap.parse_args()
    fits = Path(a.fights)
    rows = [json.loads(line) for line in open(fits, encoding="utf-8") if line.strip()]
    if a.max_rows:
        rows = rows[:a.max_rows]
    obs_all, mask_all, dmg_all, post_all = [], [], [], []
    skipped = 0
    for i, row in enumerate(rows):
        env = native.Env()
        env.start_combat(row)
        obs = np.asarray(env.observe(), dtype=np.float32)
        mask = np.asarray(env.mask(), dtype=bool)
        if not mask.any():
            skipped += 1
            continue
        hp = float(row.get("hp", obs[0]) or 0.0)
        max_hp = max(1.0, float(row.get("max_hp", obs[1]) or 1.0))
        loss = max(0.0, float(row.get("human_hp_loss", 0.0) or 0.0))
        post = float(np.clip((hp - loss) / max_hp, 0.0, 1.0))
        obs_all.append(obs)
        mask_all.append(mask)
        dmg_all.append(float(incoming_damage_target(obs)))
        post_all.append(post)
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(rows)} fights", flush=True)
    if not obs_all:
        raise SystemExit("no usable human fight rows")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, obs=np.stack(obs_all).astype(np.float32),
                        mask=np.stack(mask_all).astype(bool),
                        dmg_target=np.asarray(dmg_all, dtype=np.float32),
                        post_target=np.asarray(post_all, dtype=np.float32))
    meta = {
        "schema": 1,
        "source": str(fits.resolve()),
        "source_sha256": sha256(fits),
        "source_rows": len(rows),
        "rows": len(obs_all),
        "skipped": skipped,
        "obs_shape": list(obs_all[0].shape),
        "dmg_target_mean": float(np.mean(dmg_all)),
        "post_target_mean": float(np.mean(post_all)),
        "built_by": "tools/build_combat_aux_data.py",
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(obs_all)} rows -> {out} ({out.stat().st_size} bytes); "
          f"dmg_mean {meta['dmg_target_mean']:.4f}, post_mean {meta['post_target_mean']:.4f}", flush=True)


if __name__ == "__main__":
    main()
