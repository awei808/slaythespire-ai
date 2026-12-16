"""Mix AI and human combat scenarios into one run-disjoint train/val/test dataset.

The input files are single-fight scenario JSONL (`ai_fights.py` / `human_fights.py`).  Output rows keep every
field of the source row; only `run` is rewritten for human rows (offset by HUMAN_RUN_OFFSET) so that the AI and
human run ids can never collide, and `source` is set to `ai` / `human`.  `run_seed` is the original full-run
seed (AI episodes.jsonl `seed`, human runs `seed_played` masked to unsigned 64-bit like `native.Env.reset`
seeds) and is copied through untouched, both into the mixed JSONL and into the per-split `run_seeds` lists.

The human file is the scarce source (about 7.7k fights from 830 runs), so it is kept whole and the AI file is
subsampled down until humans are `--human-frac` of the fights (default 20%).  Nothing is duplicated: if the
human file is larger than the requested share, the human side is subsampled instead.  All sampling and the
run-level 80/10/10 split are seeded, and rows are written in a stable order, so re-running with the same
inputs and flags reproduces both output files byte for byte.

Use the uncapped/full AI bank (or a shuffled sample of it). ``ai_fights.py`` writes episodes in file order and
``--max-fights 120000`` therefore stops inside the earliest (act-1-heavy) runs: the capped file is act-1 biased.

AI episodes reuse seeds (81,754 episodes of the 46M run share 16,562 seeds), so a run-level split can put the
same seed in train and test.  ``--group-by-seed`` splits whole seed groups instead (still never splitting a run);
the default stays run-level as specified.

    python tools/mix_combat_data.py --ai ../data/sts_human/ai_fights_cards_46m_full.jsonl \
        --human ../data/sts_human/final_2020_11_30/fights_silent_a20.jsonl \
        --out ../data/sts_human/final_2020_11_30/combat_mix.jsonl \
        --split-json ../data/sts_human/final_2020_11_30/combat_mix_split.json
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

HUMAN_RUN_OFFSET = 10_000_000_000
ROOM_FALLBACK = {3: "ELITE", 4: "MONSTER", 6: "BOSS"}


def room_names():
    """Room id -> name, taken from the native bindings when they are importable."""
    try:
        import sys

        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root / "bindings"))
        from sts_rl import native

        return {i: n for i, n in enumerate(native.ROOM_NAMES)}
    except Exception:
        return ROOM_FALLBACK


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def order_key(row):
    return (int(row["run"]), int(row["floor"]), int(row["encounter"]))


def balanced_subsample(rows, human_n, human_frac, rng):
    """Keep enough AI rows so humans are `human_frac` of the mix; no row is duplicated."""
    if human_frac <= 0 or human_n == 0:
        return rows
    target_ai = int(round(human_n * (1.0 - human_frac) / human_frac))
    target_ai = max(0, min(target_ai, len(rows)))
    if target_ai >= len(rows):
        return rows
    picked = rng.sample(range(len(rows)), target_ai)
    return [rows[i] for i in sorted(picked)]


def counts(rows, rooms):
    out = {
        "scenarios": len(rows),
        "runs": len({int(r["run"]) for r in rows}),
        "source": dict(sorted(Counter(str(r.get("source", "?")) for r in rows).items())),
        "run_seeds": {
            src: sorted({int(r["run_seed"]) for r in rows if r.get("source") == src})
            for src in sorted({str(r.get("source", "?")) for r in rows})
        },
        "act": dict(sorted(Counter(str(int(r["act"])) for r in rows).items())),
        "room": dict(sorted(Counter(rooms.get(int(r["room"]), str(int(r["room"]))) for r in rows).items())),
        "act_room": dict(sorted(Counter(
            f"{int(r['act'])}/{rooms.get(int(r['room']), str(int(r['room'])))}" for r in rows).items())),
        "encounter": dict(sorted(Counter(str(int(r["encounter"])) for r in rows).items())),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ai", required=True)
    ap.add_argument("--human", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split-json", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--human-frac", type=float, default=0.20)
    ap.add_argument("--group-by-seed", action="store_true",
                    help="split whole run_seed groups (AI seeds repeat across episodes) instead of single runs")
    ap.add_argument("--min-build", default=None,
                    help="reject human rows without build_version >= YYYY-MM-DD (e.g. 2020-11-30)")
    a = ap.parse_args()
    rooms = room_names()

    ai = load(a.ai)
    human = load(a.human)
    if a.min_build:
        bad = [r for r in human if not r.get("build_version")
               or str(r["build_version"])[:10] < a.min_build]
        if bad:
            raise SystemExit(f"{len(bad)} human rows lack build_version >= {a.min_build} "
                             f"(first: {bad[0].get('run')}, {bad[0].get('floor')}, {bad[0].get('build_version')!r})")
    human_builds = dict(sorted(Counter(str(r.get("build_version", "")) for r in human).items()))
    for r in ai + human:
        if "run_seed" not in r:
            raise SystemExit(f"scenario without run_seed (regenerate with the updated ai_fights/human_fights)")
    for src, rows in (("ai", ai), ("human", human)):
        by_run = {}
        for r in rows:
            prev = by_run.setdefault(int(r["run"]), int(r["run_seed"]))
            if prev != int(r["run_seed"]):
                raise SystemExit(f"{src} run {r['run']} has two run_seeds ({prev}, {r['run_seed']})")
    for r in ai:
        r["source"] = "ai"
    for r in human:
        r["run"] = int(r["run"]) + HUMAN_RUN_OFFSET
        r["source"] = "human"

    rng_pick = random.Random(a.seed)
    rng_split = random.Random(a.seed ^ 0x5DEECE66D)
    ai_sorted = sorted(ai, key=order_key)
    human_sorted = sorted(human, key=order_key)
    ai_kept = balanced_subsample(ai_sorted, len(human_sorted), a.human_frac, rng_pick)
    mixed = sorted(ai_kept + human_sorted, key=order_key)

    runs = sorted({int(r["run"]) for r in mixed})
    ai_runs = {int(r["run"]) for r in ai_kept}
    if ai_runs & {int(r["run"]) for r in human_sorted}:
        raise SystemExit("run id collision between AI and human scenarios")
    rng_split.shuffle(runs)
    n = len(runs)
    n_val = max(1, int(round(n * 0.10))) if n >= 3 else 0
    n_test = max(1, int(round(n * 0.10))) if n >= 3 else 0
    if a.group_by_seed:
        seed_of = {int(r["run"]): int(r["run_seed"]) for r in mixed}
        groups = {}
        for run in runs:
            groups.setdefault(seed_of[run], []).append(run)
        order = sorted(groups)
        rng_split.shuffle(order)
        test_runs, val_runs, i = set(), set(), 0
        while i < len(order) and len(test_runs) < n_test:
            test_runs.update(groups[order[i]])
            i += 1
        while i < len(order) and len(val_runs) < n_val and i < len(order) - 1:
            val_runs.update(groups[order[i]])
            i += 1
        sets = {"test": test_runs, "val": val_runs,
                "train": set(runs) - test_runs - val_runs}
    else:
        sets = {
            "test": set(runs[:n_test]),
            "val": set(runs[n_test:n_test + n_val]),
            "train": set(runs[n_test + n_val:]),
        }
    if len(set().union(*sets.values())) != n or sum(len(s) for s in sets.values()) != n:
        raise SystemExit("run split is not disjoint")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    by_split = {k: [] for k in ("train", "val", "test")}
    for r in mixed:
        for name, ids in sets.items():
            if int(r["run"]) in ids:
                by_split[name].append(r)
                break
        else:
            raise SystemExit(f"run {r['run']} is in no split")
    with open(a.out, "w", encoding="utf-8") as f:
        for r in mixed:
            f.write(json.dumps(r) + "\n")

    report = {
        "generated_by": "tools/mix_combat_data.py",
        "seed": a.seed,
        "human_frac_target": a.human_frac,
        "human_run_offset": HUMAN_RUN_OFFSET,
        "split_by": ("run_seed groups, 80/10/10, seeded shuffle" if a.group_by_seed
                     else "run, 80/10/10, seeded shuffle"),
        "inputs": {
            "ai": {"path": str(Path(a.ai).resolve()), "fights_in": len(ai), "fights_used": len(ai_kept),
                   "runs_in": len({int(r["run"]) for r in ai})},
            "human": {"path": str(Path(a.human).resolve()), "fights_in": len(human),
                      "fights_used": len(human_sorted), "runs_in": len({int(r["run"]) for r in human}),
                      "min_build": a.min_build, "builds": human_builds},
        },
        "output": {"path": str(Path(a.out).resolve()), "scenarios": len(mixed), "runs": len(runs)},
        "splits": {},
    }
    for name in ("train", "val", "test"):
        rows = by_split[name]
        block = counts(rows, rooms)
        block["runs"] = sorted(sets[name])
        report["splits"][name] = block

    assert report["output"]["runs"] == sum(len(s) for s in sets.values())
    with open(a.split_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, sort_keys=True)
        f.write("\n")

    print(f"wrote {len(mixed)} scenarios ({len(ai_kept)} ai + {len(human_sorted)} human) -> {a.out}")
    for name in ("train", "val", "test"):
        b = report["splits"][name]
        print(f"  {name:5s} runs {b['runs'].__len__():5d} scenarios {b['scenarios']:6d} "
              f"source {b['source']} act {b['act']}")
    print(f"split report -> {a.split_json}")


if __name__ == "__main__":
    main()
