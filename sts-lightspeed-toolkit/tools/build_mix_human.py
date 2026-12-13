"""Build a 10M-mixed combat dataset: standard human+AI mix, extra human-fight weight, corrected fair cards.

    python tools/build_mix_human.py --mix /workspace/data/sts_human/combat_cards_46m_mix.jsonl \
        --split /workspace/data/sts_human/combat_cards_46m_split.json \
        --fair /workspace/data/sts_human/synthetic_single_card_relic_fair_v2.jsonl \
        --out-data /workspace/data/sts_human/combat_mix_human_fair.jsonl \
        --out-split /workspace/data/sts_human/combat_mix_human_fair_split.json

Rules:
- keep every mix row and its original train/val/test split (no leakage);
- duplicate only *human* rows whose run is in the train split (--human-copies extra copies);
- append the corrected fair single-card rows with run ids offset by --fair-run-offset, split 80/10/10 by run;
- write a split file that covers every row exactly once.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--fair", required=True)
    ap.add_argument("--out-data", required=True)
    ap.add_argument("--out-split", required=True)
    ap.add_argument("--human-copies", type=int, default=1, help="extra copies of train human rows")
    ap.add_argument("--fair-run-offset", type=int, default=20_000_000_000)
    a = ap.parse_args()

    mix = [json.loads(line) for line in open(a.mix, encoding="utf-8")]
    sp = json.load(open(a.split, encoding="utf-8"))
    S = sp.get("splits", sp)
    tr, va, te = set(S["train"]["runs"]), set(S["val"]["runs"]), set(S["test"]["runs"])

    human_train = [r for r in mix if r.get("source") == "human" and int(r["run"]) in tr]
    extra = human_train * a.human_copies

    fair = [json.loads(line) for line in open(a.fair, encoding="utf-8")]
    for r in fair:
        r["run"] = int(r["run"]) + a.fair_run_offset
    fair_runs = sorted({int(r["run"]) for r in fair})
    random.Random(0).shuffle(fair_runs)
    n = len(fair_runs)
    ftr = set(fair_runs[: int(n * 0.8)])
    fva = set(fair_runs[int(n * 0.8): int(n * 0.9)])
    fte = set(fair_runs[int(n * 0.9):])

    tr |= ftr
    va |= fva
    te |= fte
    out_sp = {"splits": {"train": {"runs": sorted(tr)}, "val": {"runs": sorted(va)},
                         "test": {"runs": sorted(te)}},
              "generated_by": "tools/build_mix_human.py",
              "human_copies": a.human_copies, "fair_run_offset": a.fair_run_offset}

    rows = mix + extra + fair
    with open(a.out_data, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(out_sp, open(a.out_split, "w", encoding="utf-8"), indent=1)

    by_split = {}
    for name, runs in (("train", tr), ("val", va), ("test", te)):
        by_split[name] = Counter(r.get("source") for r in rows if int(r["run"]) in runs)
        total = sum(by_split[name].values())
        print(name, "rows", total, dict(by_split[name]))
    print("wrote", len(rows), "rows to", a.out_data)
    print("wrote split to", a.out_split, "runs", len(tr), len(va), len(te))


if __name__ == "__main__":
    main()
