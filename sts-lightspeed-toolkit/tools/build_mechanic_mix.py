#!/usr/bin/env python3
"""Attach the single-mechanic enemy curriculum to an existing combat mix (train-only).

    python tools/build_mechanic_mix.py \
        --mix ../data/sts_human/final_2020_11_30/combat_v21_archive_v31.jsonl \
        --split ../data/sts_human/final_2020_11_30/combat_v21_archive_v31_split.json \
        --mechanic ../data/sts_human/synthetic_mechanic_v1.jsonl \
        --copies 20 --out-data ../data/sts_human/final_2020_11_30/combat_v21_archive_v31_mech.jsonl \
        --out-split ../data/sts_human/final_2020_11_30/combat_v21_archive_v31_mech_split.json
"""
import argparse
import copy
import json
from collections import Counter
from pathlib import Path


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mix", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--mechanic", required=True)
    ap.add_argument("--copies", type=int, default=20)
    ap.add_argument("--out-data", required=True)
    ap.add_argument("--out-split", required=True)
    a = ap.parse_args()
    mix = load_jsonl(a.mix)
    split = json.loads(Path(a.split).read_text(encoding="utf-8"))
    sp = split.get("splits", split)
    sets = {k: {int(x) for x in sp[k]["runs"]} for k in ("train", "val", "test")}
    mech = load_jsonl(a.mechanic)
    next_run = max(int(r["run"]) for r in mix) + 1
    added = []
    for _ in range(max(1, a.copies)):
        for row in mech:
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
    out_split["generated_by"] = "tools/build_mechanic_mix.py"
    out_split["output"] = {"path": str(Path(a.out_data).resolve()), "scenarios": len(rows),
                           "runs": len(set().union(*sets.values()))}
    out_split["mechanic_source"] = str(Path(a.mechanic).resolve())
    out_split["mechanic_copies"] = max(1, a.copies)
    out_split["mechanic_rows"] = len(added)
    Path(a.out_data).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    Path(a.out_split).write_text(json.dumps(out_split, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} rows: base {len(mix)} + mechanic {len(added)}; train runs {len(sets['train'])}")


if __name__ == "__main__":
    main()
