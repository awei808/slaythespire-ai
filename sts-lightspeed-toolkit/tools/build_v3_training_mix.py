"""Build a mixed combat dataset for the v3 curriculum smoke test.

The standard mix keeps its original train/val/test split.  Every v3 scenario is copied ``--copies`` times into
train only, with fresh run ids; val/test remain the original standard mix so the pass4 number stays comparable.
"""
import argparse
import json
from pathlib import Path


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--v3-dir", required=True)
    ap.add_argument("--v3-suffix", default="v3", help="v3 or v31: curriculum file suffix")
    ap.add_argument("--out-data", required=True)
    ap.add_argument("--out-split", required=True)
    ap.add_argument("--copies", type=int, default=64)
    a = ap.parse_args()

    mix = load_jsonl(a.mix)
    split = json.loads(Path(a.split).read_text(encoding="utf-8"))
    sp = split.get("splits", split)
    sets = {k: {int(x) for x in sp[k]["runs"]} for k in ("train", "val", "test")}
    s = a.v3_suffix
    v3_files = [f"synthetic_single_card_relic_{s}.jsonl", f"synthetic_synergy_discard_{s}.jsonl",
                f"synthetic_synergy_shiv_{s}.jsonl", f"synthetic_synergy_poison_{s}.jsonl"]
    v3 = []
    for name in v3_files:
        v3.extend(load_jsonl(Path(a.v3_dir) / name))

    next_run = max(int(r["run"]) for r in mix) + 1
    added = []
    for k in range(max(1, a.copies)):
        for row in v3:
            r = dict(row)
            r["run"] = next_run
            next_run += 1
            added.append(r)
            sets["train"].add(int(r["run"]))
    rows = mix + added
    out_split = {"splits": {k: {"runs": sorted(v)} for k, v in sets.items()}}
    Path(a.out_data).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    Path(a.out_split).write_text(json.dumps(out_split, ensure_ascii=False), encoding="utf-8")
    n_train = len(sets["train"])
    print(f"wrote {len(rows)} rows: standard {len(mix)} + v3 {len(added)}; "
          f"train runs {n_train}, v3 share {100.0 * len(added) / max(1, len(rows)):.1f}%")


if __name__ == "__main__":
    main()
