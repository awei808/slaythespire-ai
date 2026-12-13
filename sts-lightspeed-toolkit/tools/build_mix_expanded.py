"""Build an expanded v2 combat mix: standard mix + human 2x + v2 self-play fights + 64-seed fair cards.

    python tools/build_mix_expanded.py \
        --mix /workspace/data/sts_human/combat_cards_46m_mix.jsonl \
        --split /workspace/data/sts_human/combat_cards_46m_split.json \
        --fair /workspace/data/sts_human/synthetic_single_card_relic_fair_v2_64.jsonl \
        --ai-v2 /workspace/data/sts_human/ai_fights_v2.jsonl \
        --out-data /workspace/data/sts_human/combat_v2_expanded.jsonl \
        --out-split /workspace/data/sts_human/combat_v2_expanded_split.json

- keeps the original mix split (no test leakage);
- duplicates train human rows (--human-copies);
- adds all v2 AI fights in acts 2/3 and a capped random sample of act-1 v2 fights, run ids offset,
  assigned to train only;
- appends the corrected fair rows with run ids offset and an 80/10/10 run split.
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
    ap.add_argument("--ai-v2", required=True)
    ap.add_argument("--out-data", required=True)
    ap.add_argument("--out-split", required=True)
    ap.add_argument("--human-copies", type=int, default=1)
    ap.add_argument("--ai-v2-act1", type=int, default=30000)
    ap.add_argument("--ai-v2-run-offset", type=int, default=50_000_000_000)
    ap.add_argument("--fair-run-offset", type=int, default=20_000_000_000)
    a = ap.parse_args()

    mix = [json.loads(line) for line in open(a.mix, encoding="utf-8")]
    sp = json.load(open(a.split, encoding="utf-8"))
    S = sp.get("splits", sp)
    tr, va, te = set(S["train"]["runs"]), set(S["val"]["runs"]), set(S["test"]["runs"])

    human_train = [r for r in mix if r.get("source") == "human" and int(r["run"]) in tr]
    extra_human = human_train * a.human_copies

    ai = [json.loads(line) for line in open(a.ai_v2, encoding="utf-8")]
    ai23 = [r for r in ai if int(r.get("act", 0)) >= 2 and int(r.get("act", 0)) <= 3]
    ai1 = [r for r in ai if int(r.get("act", 0)) == 1]
    random.Random(0).shuffle(ai1)
    ai1 = ai1[: max(0, a.ai_v2_act1)]
    ai_use = ai23 + ai1
    for r in ai_use:
        r["run"] = int(r["run"]) + a.ai_v2_run_offset
        r["source"] = "ai_v2"
    ai_runs = {int(r["run"]) for r in ai_use}
    tr |= ai_runs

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

    rows = mix + extra_human + ai_use + fair
    out_sp = {"splits": {"train": {"runs": sorted(tr)}, "val": {"runs": sorted(va)},
                         "test": {"runs": sorted(te)}},
              "generated_by": "tools/build_mix_expanded.py",
              "human_copies": a.human_copies, "ai_v2_act1": a.ai_v2_act1,
              "ai_v2_run_offset": a.ai_v2_run_offset, "fair_run_offset": a.fair_run_offset}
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
