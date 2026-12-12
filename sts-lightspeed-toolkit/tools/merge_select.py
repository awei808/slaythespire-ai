"""Merge the old DISCARD select screens with the scripted WLP/power RETAIN screens.

    python tools/merge_select.py --discard runs/card_select_dataset_51m_200 \
        --retain runs/card_select_wlp --out runs/card_select_wlp_discard
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load(d):
    d = Path(d)
    z = np.load(d / "select_states.npz")
    labels = [json.loads(line) for line in open(d / "labels.jsonl", encoding="utf-8")]
    return z["obs"], z["mask"], labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--discard", required=True)
    ap.add_argument("--retain", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    obs, mask, labels = [], [], []
    for src, task in ((a.discard, "discard"), (a.retain, "retain")):
        o, m, ls = load(src)
        for i, r in enumerate(ls):
            best = r.get("best") or []
            if r.get("task") == task and len(best) == 1:
                obs.append(o[i])
                mask.append(m[i])
                labels.append(r)
    np.savez_compressed(out / "select_states.npz", obs=np.stack(obs), mask=np.stack(mask))
    (out / "labels.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in labels),
                                      encoding="utf-8")
    print(f"wrote {len(labels)} screens to {out} ({sum(1 for r in labels if r['task']=='discard')} discard, "
          f"{sum(1 for r in labels if r['task']=='retain')} retain)")


if __name__ == "__main__":
    main()
