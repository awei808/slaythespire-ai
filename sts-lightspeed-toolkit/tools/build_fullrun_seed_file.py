"""Build the full-run seed files for the next (whole-run) training phase.

B (training) = train split run seeds (ai + human) + ``--extra-old`` unique original episode seeds that no combat
scenario was drawn from (their episode index is in no split, and the seed is in no split seed list), sampled
deterministically from ``episodes.jsonl``.
D (held-out) = test split run seeds (ai + human).

The fixed 777 evaluation seeds (``run_seed(777, i)``, i = 0..999) are excluded from both files.  Seeds are the
unsigned 64-bit values the simulator takes (``native.Env.reset``): AI episode ``seed`` as-is, human
``seed_played & 2**64-1`` already normalised by ``human_fights.py``.

    python tools/build_fullrun_seed_file.py \
        --split-json ../data/sts_human/combat_cards_46m_split.json \
        --episodes runs/silent_a20_next_3080ti_cards_50m/episodes.jsonl \
        --out-b ../data/sts_human/fullrun_seeds_train.txt \
        --out-d ../data/sts_human/fullrun_seeds_heldout.txt

Outputs are one seed per line (sorted), so the script is idempotent for fixed inputs and ``--seed``.  The 46M
episodes contain only ~16.5k unique AI seeds and ~15k of them are already in the combat splits, so ``--extra-old
5000`` leaves a shortfall (B ~14.7k).  No seed is ever duplicated unless ``--cycle-to N`` is passed explicitly,
in which case the shuffled B list is repeated to N entries; B-only training must otherwise stop when the trainer
reports ``seed_pool_left = 0`` (about B size x mean episode length steps).
"""
import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bindings"))
from sts_rl.seeds import run_seed  # noqa: E402

HUMAN_RUN_OFFSET = 10_000_000_000
EVAL_SEED_BASE = 777
EVAL_SEEDS = {run_seed(EVAL_SEED_BASE, i) for i in range(1000)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_seeds(path, seeds):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for s in sorted(seeds):
            f.write(f"{int(s)}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-json", required=True)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--out-b", required=True)
    ap.add_argument("--out-d", required=True)
    ap.add_argument("--out-meta", default="")
    ap.add_argument("--extra-old", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cycle-to", type=int, default=0,
                    help="repeat the shuffled B list up to at least N entries (explicit duplication)")
    a = ap.parse_args()
    meta_path = Path(a.out_meta) if a.out_meta else Path(a.out_b).with_suffix(".meta.json")

    split = json.load(open(a.split_json, encoding="utf-8"))
    parts = split["splits"]
    seeds = {k: {src: {int(s) for s in v} for src, v in parts[k]["run_seeds"].items()}
             for k in ("train", "val", "test")}
    split_ids = {k: {int(r) for r in parts[k]["runs"]} for k in ("train", "val", "test")}
    ai_ids = {i for k in split_ids for i in split_ids[k] if i < HUMAN_RUN_OFFSET}
    all_split_seeds = set().union(*(seeds[k][s] for k in seeds for s in seeds[k]))

    ep_seed = {}
    ep_len = {}
    for line in open(a.episodes, encoding="utf-8"):
        e = json.loads(line)
        ep_seed[int(e["index"])] = int(e["seed"])
        ep_len[int(e["index"])] = int(e.get("length", 0))

    train_seeds = set().union(*seeds["train"].values())
    test_seeds = set().union(*seeds["test"].values())
    train_eval = train_seeds & EVAL_SEEDS
    test_eval = test_seeds & EVAL_SEEDS
    train = train_seeds - EVAL_SEEDS
    heldout = test_seeds - EVAL_SEEDS

    candidates = {s for i, s in ep_seed.items() if i not in ai_ids} - all_split_seeds - EVAL_SEEDS
    k = min(max(0, a.extra_old), len(candidates))
    rng = random.Random(a.seed)
    extra = set(rng.sample(sorted(candidates), k))
    b = train | extra

    assert not b & heldout, f"B and D overlap: {len(b & heldout)} seeds"
    assert heldout, "D is empty"
    old_only = set(ep_seed.values()) - all_split_seeds
    for s in extra:
        assert s in old_only, s
    for s in b:
        assert s in train_seeds or s in ep_seed.values(), s

    out_b, out_d = Path(a.out_b), Path(a.out_d)
    cycled = bool(a.cycle_to and a.cycle_to > len(b))
    if cycled:
        order = sorted(b)
        random.Random(a.seed ^ 0x9E3779B97F4A7C15).shuffle(order)
        entries = [order[i % len(order)] for i in range(a.cycle_to)]
        Path(out_b).parent.mkdir(parents=True, exist_ok=True)
        with open(out_b, "w", encoding="utf-8", newline="\n") as f:
            for s in entries:
                f.write(f"{int(s)}\n")
    else:
        write_seeds(out_b, b)
    write_seeds(out_d, heldout)

    lens = [ln for i, ln in ep_len.items() if ep_seed[i] in b]
    mean_len = sum(lens) / len(lens) if lens else 0.0
    max_clean_steps = int(round(len(b) * mean_len))
    warnings = []
    if len(extra) < a.extra_old:
        warnings.append(f"extra-old shortfall: requested {a.extra_old}, pool {len(candidates)}, used {len(extra)}")
    warnings.append(f"B has {len(b)} unique seeds; at mean episode length {mean_len:.1f} a B-only FIFO pool "
                    f"supports about {max_clean_steps} steps; stop when the trainer logs seed_pool_left = 0 "
                    f"or pass --cycle-to N (duplicates seeds)")

    by_source_b = {src: len(seeds["train"][src] - EVAL_SEEDS) for src in seeds["train"]}
    by_source_b["extra_old"] = len(extra)
    by_source_d = {src: len(seeds["test"][src] - EVAL_SEEDS) for src in seeds["test"]}
    splits_stats = {k: {"scenarios": parts[k]["scenarios"], "runs": len(parts[k]["runs"]),
                        "run_seeds": {src: len(v) for src, v in seeds[k].items()}} for k in parts}
    overlaps = {
        "train_val_ai": len(seeds["train"]["ai"] & seeds["val"]["ai"]),
        "train_test_ai": len(seeds["train"]["ai"] & seeds["test"]["ai"]),
        "val_test_ai": len(seeds["val"]["ai"] & seeds["test"]["ai"]),
        "train_val_human": len(seeds["train"]["human"] & seeds["val"]["human"]),
        "train_test_human": len(seeds["train"]["human"] & seeds["test"]["human"]),
        "val_test_human": len(seeds["val"]["human"] & seeds["test"]["human"]),
    }
    meta = {
        "generated_by": "tools/build_fullrun_seed_file.py",
        "inputs": {"split_json": str(Path(a.split_json).resolve()),
                   "episodes": str(Path(a.episodes).resolve())},
        "seed": a.seed,
        "extra_old_requested": a.extra_old,
        "extra_old_pool": len(candidates),
        "extra_old_used": len(extra),
        "extra_old_shortfall": max(0, a.extra_old - len(extra)),
        "eval_seed_base": EVAL_SEED_BASE,
        "eval_seeds": len(EVAL_SEEDS),
        "eval_excluded_from_b": len(train_eval),
        "eval_excluded_from_d": len(test_eval),
        "B": {"path": str(out_b.resolve()), "count": len(b),
              "entries": a.cycle_to if cycled else len(b), "cycled": cycled,
              "by_source": by_source_b, "sha256": sha256(out_b), "meets_2048": len(b) >= 2048,
              "mean_episode_length": round(mean_len, 2), "max_clean_steps": max_clean_steps},
        "D": {"path": str(out_d.resolve()), "count": len(heldout), "by_source": by_source_d,
              "sha256": sha256(out_d)},
        "B_minus_D": len(b - heldout),
        "overlap_B_D": len(b & heldout),
        "warnings": warnings,
        "split_seed_stats": splits_stats,
        "split_seed_overlaps": overlaps,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
        f.write("\n")

    print(f"B {len(b)} seeds ({by_source_b}) -> {out_b} "
          f"[entries {a.cycle_to if cycled else len(b)}, cycled {cycled}]")
    print(f"D {len(heldout)} seeds ({by_source_d}) -> {out_d}")
    print(f"overlap B/D {len(b & heldout)}; B >= 2048: {len(b) >= 2048}; "
          f"extra-old requested {a.extra_old}, pool {len(candidates)}, used {len(extra)}")
    print(f"B-only budget: mean episode {mean_len:.1f} steps, ~{max_clean_steps} steps before pool exhaustion")
    print(f"eval 777 excluded: {len(train_eval)} from B, {len(test_eval)} from D")
    for w in warnings:
        print(f"WARNING: {w}")
    print(f"meta -> {meta_path}")


if __name__ == "__main__":
    main()
