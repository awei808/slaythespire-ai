"""Build a mixed combat dataset for the v3 curriculum smoke test.

The standard mix keeps its original train/val/test split.  Every v3 scenario is copied ``--copies`` times into
train only, with fresh run ids; val/test remain the original standard mix so the pass4 number stays comparable.
"""
import argparse
import copy
import json
from collections import Counter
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
    out_split = copy.deepcopy(split)
    if "splits" not in out_split:
        out_split = {"splits": out_split}
    blocks = out_split["splits"]
    for k in ("train", "val", "test"):
        rs = [r for r in rows if int(r["run"]) in sets[k]]
        block = blocks.setdefault(k, {})
        block["runs"] = sorted(sets[k])
        block["scenarios"] = len(rs)
        block["source"] = dict(sorted(Counter(str(r.get("source")) for r in rs).items()))
        block["act"] = dict(sorted(Counter(str(int(r.get("act", 0))) for r in rs).items()))
        block["room"] = dict(sorted(Counter(str(int(r.get("room", 0))) for r in rs).items()))
    out_split["generated_by"] = "tools/build_v3_training_mix.py"
    out_split["output"] = {"path": str(Path(a.out_data).resolve()), "scenarios": len(rows),
                           "runs": len(set().union(*sets.values()))}
    out_split["v3_suffix"] = s
    out_split["v3_copies"] = max(1, a.copies)
    out_split["v3_rows"] = len(added)
    Path(a.out_data).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    Path(a.out_split).write_text(json.dumps(out_split, indent=1) + "\n", encoding="utf-8")
    n_train = len(sets["train"])
    print(f"wrote {len(rows)} rows: standard {len(mix)} + v3 {len(added)}; "
          f"train runs {n_train}, v3 share {100.0 * len(added) / max(1, len(rows)):.1f}%")


if __name__ == "__main__":
    main()
