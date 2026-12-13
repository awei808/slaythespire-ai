"""Build the large v2 combat mix from the old 46M AI archive + human + 64-seed fair.

    python tools/build_mix_archive.py --mix ... --split ... --fair ... --ai-old ... \
        --out-data /workspace/data/sts_human/combat_v2_archive.jsonl \
        --out-split /workspace/data/sts_human/combat_v2_archive_split.json

- train: human train (2x) + old AI fights whose run is in the train split + fair train;
- val/test: original mix val/test (AI+human) + fair val/test (no AI train leakage);
- the standard 6,852 test remains the original mix test split.
"""
import argparse
import json
import random
from collections import Counter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--fair", required=True)
    ap.add_argument("--ai-old", required=True)
    ap.add_argument("--out-data", required=True)
    ap.add_argument("--out-split", required=True)
    ap.add_argument("--human-copies", type=int, default=1)
    ap.add_argument("--fair-run-offset", type=int, default=20_000_000_000)
    a = ap.parse_args()

    mix = [json.loads(line) for line in open(a.mix, encoding="utf-8")]
    sp = json.load(open(a.split, encoding="utf-8"))
    S = sp.get("splits", sp)
    tr, va, te = set(S["train"]["runs"]), set(S["val"]["runs"]), set(S["test"]["runs"])

    mix_human = [r for r in mix if r.get("source") == "human"]
    human_train = [r for r in mix_human if int(r["run"]) in tr]
    human_val_test = [r for r in mix_human if int(r["run"]) in va or int(r["run"]) in te]
    mix_ai_val_test = [r for r in mix if r.get("source") != "human" and
                       (int(r["run"]) in va or int(r["run"]) in te)]
    extra_human = human_train * a.human_copies

    ai = [json.loads(line) for line in open(a.ai_old, encoding="utf-8")]
    ai_train = [r for r in ai if int(r["run"]) in tr]
    for r in ai_train:
        r["source"] = "ai_archive"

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

    rows = human_train + extra_human + human_val_test + mix_ai_val_test + ai_train + fair
    out_sp = {"splits": {"train": {"runs": sorted(tr)}, "val": {"runs": sorted(va)},
                         "test": {"runs": sorted(te)}},
              "generated_by": "tools/build_mix_archive.py",
              "human_copies": a.human_copies, "fair_run_offset": a.fair_run_offset}
    with open(a.out_data, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(out_sp, open(a.out_split, "w", encoding="utf-8"), indent=1)

    for name, runs in (("train", tr), ("val", va), ("test", te)):
        c = Counter(r.get("source") for r in rows if int(r["run"]) in runs)
        print(name, "rows", sum(c.values()), dict(c))
    print("wrote", len(rows), "rows to", a.out_data)


if __name__ == "__main__":
    main()
