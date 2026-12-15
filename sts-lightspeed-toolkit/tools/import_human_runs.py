#!/usr/bin/env python3
"""Import post-2020-11-30 human run-history files into one clean JSONL.

Accepted inputs are the extracted Baalorlord ``data/runs/{0,1,2}/*.run`` trees and the
MaT1g3R ``runs/**/*.run`` tree (or a directory/file containing ``*.run`` / ``*.jsonl``).
The importer:

  * keeps only the four vanilla characters;
  * requires ``build_version >= --min-build`` (default 2020-11-30), the last gameplay update;
  * drops daily / trial / endless / seeded runs and beta builds;
  * resolves the game's internal relic ids (Yang/Cables/Paper Frog) through ``human_fights``;
  * drops runs containing any unknown card/relic/potion/encounter name (mods, old content);
  * de-duplicates by ``play_id`` (the MaT1g3R ``chegs/all`` and per-character folders overlap);
  * writes a deterministic, source-tagged JSONL plus a manifest with every drop count.

Run with the toolkit virtualenv, e.g.::

    python tools/import_human_runs.py \
        --src ../data/sts_human/baalorlord/extracted ../data/sts_human/mat1g3r/runs \
        --out-dir ../data/sts_human/final_2020_11_30
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "examples" / "silent_a20"))
sys.path.insert(0, str(ROOT / "bindings"))

import human_fights as hf  # noqa: E402
from sts_rl import native  # noqa: E402

VANILLA = {"IRONCLAD", "THE_SILENT", "DEFECT", "WATCHER"}
BUILD_RE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})")
SKIP = {"", "SKIP", "NONE", None, "Singing Bowl"}


def build_date(value):
    m = BUILD_RE.match(str(value or ""))
    return tuple(int(x) for x in m.groups()) if m else None


def source_of(path):
    parts = [p.lower() for p in path.parts]
    if "baalorlord" in parts:
        for p in ("p0", "p1", "p2"):
            if p in parts:
                return "baalorlord", p
    if "mat1g3r" in parts:
        # .../mat1g3r/runs/<subset>/<character>/<timestamp>.run
        try:
            i = parts.index("runs")
            if i + 1 < len(parts):
                return "mat1g3r", parts[i + 1]
        except ValueError:
            pass
        return "mat1g3r", ""
    return path.parent.name, ""


def iter_inputs(srcs):
    for src in srcs:
        p = Path(src)
        if p.is_dir():
            for f in sorted(p.rglob("*.run")):
                yield f, f
            for f in sorted(p.rglob("*.jsonl")):
                yield f, f
        elif p.suffix.lower() in (".run", ".json"):
            yield p, p
        elif p.suffix.lower() == ".jsonl":
            yield p, p
        else:
            raise SystemExit(f"unsupported input: {p}")


def iter_runs(path):
    """Yield run dicts from one .run/.json file or one .jsonl file."""
    if path.suffix.lower() == ".jsonl":
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    d = json.loads(line)
                    if isinstance(d, dict):
                        yield d
        return
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if isinstance(d, dict):
        yield d
    elif isinstance(d, list):
        for x in d:
            if isinstance(x, dict):
                yield x.get("event", x)


def names_in_run(run):
    """Yield (kind, name) pairs that should resolve against the simulator tables."""
    for n in run.get("master_deck") or []:
        yield "card", n
    for c in run.get("card_choices") or []:
        if c.get("picked") not in SKIP:
            yield "card", c.get("picked")
        for n in c.get("not_picked") or []:
            yield "card", n
    for e in run.get("event_choices") or []:
        for key in ("cards_obtained", "cards_removed", "cards_transformed", "cards_upgraded"):
            for n in e.get(key) or []:
                yield "card", n
        for n in e.get("relics_obtained") or []:
            yield "relic", n
        for n in e.get("relics_lost") or []:
            yield "relic", n
        for n in e.get("potions_obtained") or []:
            yield "potion", n
    for n in run.get("relics") or []:
        yield "relic", n
    for z in run.get("relics_obtained") or []:
        yield "relic", z.get("key")
    for z in run.get("boss_relics") or []:
        if z.get("picked"):
            yield "relic", z.get("picked")
        for n in z.get("not_picked") or []:
            yield "relic", n
    for z in run.get("potions_obtained") or []:
        yield "potion", z.get("key")
    for n in run.get("items_purchased") or []:
        yield "item", n
    for n in run.get("items_purged") or []:
        yield "card", n
    for c in run.get("campfire_choices") or []:
        if c.get("key") == "SMITH" and c.get("data"):
            yield "card", c.get("data")
    for z in run.get("shop_contents") or []:
        for n in z.get("cards") or []:
            yield "card", n
        for n in z.get("relics") or []:
            yield "relic", n
        for n in z.get("potions") or []:
            yield "potion", n
    for z in run.get("rewards_skipped") or []:
        for n in z.get("relics") or []:
            yield "relic", n
        for n in z.get("potions") or []:
            yield "potion", n
    for key in ("potions_obtained_alchemize", "potions_obtained_entropic_brew"):
        for n in run.get(key) or []:
            yield "potion", n
    for floors in (run.get("potion_use_per_floor") or []), (run.get("potion_discard_per_floor") or []):
        for row in floors:
            for n in row or []:
                yield "potion", n
    for z in run.get("damage_taken") or []:
        yield "encounter", z.get("enemies")


def resolve(kind, name):
    if isinstance(name, (list, tuple)):
        return all(resolve(kind, x) for x in name)
    if not isinstance(name, str):
        return False
    if name in SKIP:
        return True
    if kind == "card":
        return hf.card_of(name)[0] is not None
    if kind == "relic":
        return hf.relic_of(name) is not None
    if kind == "potion":
        return hf.bot_of(name) is not None
    if kind == "encounter":
        return hf.ENCOUNTER.get(hf.norm(name)) is not None
    if kind == "item":
        return (hf.card_of(name)[0] is not None or hf.relic_of(name) is not None
                or hf.bot_of(name) is not None)
    return False


def classify(run, min_build, allow_beta):
    char = run.get("character_chosen")
    if char not in VANILLA:
        return "nonvanilla"
    if run.get("is_daily") or run.get("is_trial") or run.get("is_endless") or run.get("chose_seed"):
        return "special"
    if run.get("is_beta") and not allow_beta:
        return "beta"
    b = build_date(run.get("build_version"))
    if b is None or b < min_build:
        return "pre_build"
    for kind, name in names_in_run(run):
        if not resolve(kind, name):
            return f"unknown_{kind}"
    if not 10 <= len(run.get("master_deck") or []) <= 80:
        return "deck_size"
    return None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", nargs="+", required=True,
                    help="directories/files containing .run or .jsonl")
    ap.add_argument("--out-dir", default=str(ROOT.parent / "data" / "sts_human" / "final_2020_11_30"))
    ap.add_argument("--min-build", default="2020-11-30", help="YYYY-MM-DD; last gameplay update")
    ap.add_argument("--allow-beta", action="store_true")
    ap.add_argument("--max-runs", type=int, default=0)
    a = ap.parse_args()
    min_build = build_date(a.min_build)
    if min_build is None:
        raise SystemExit(f"bad --min-build: {a.min_build}")
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    by_id = {}
    seen_files = 0
    duplicates = 0
    reasons = Counter()
    source_counts = Counter()
    for path, _ in iter_inputs(a.src):
        source, subset = source_of(path)
        for run in iter_runs(path):
            seen_files += 1
            pid = run.get("play_id")
            key = pid or f"{path}:{seen_files}"
            if key in by_id:
                duplicates += 1
                continue
            by_id[key] = (source, subset, path, run)

    kept = []
    for key, (source, subset, path, run) in by_id.items():
        why = classify(run, min_build, a.allow_beta)
        if why:
            reasons[why] += 1
            continue
        run = dict(run)
        run["_source"] = source
        run["_subset"] = subset
        run["_file"] = str(path)
        kept.append(run)
    kept.sort(key=lambda r: (r.get("_source", ""), int(r.get("timestamp") or 0), str(r.get("play_id") or "")))
    for i, run in enumerate(kept):
        run["_run_index"] = i
        source_counts[run["_source"]] += 1
    if a.max_runs:
        kept = kept[:a.max_runs]

    silence = [r for r in kept if r.get("character_chosen") == "THE_SILENT"]
    silent_a20 = [r for r in silence if r.get("ascension_level") == 20]
    all_path = out_dir / "human_runs.jsonl"
    silent_path = out_dir / "human_runs_silent_a20.jsonl"
    write_jsonl(all_path, kept)
    write_jsonl(silent_path, silent_a20)

    manifest = {
        "source": "Baalorlord profiles 0/1/2 + MaT1g3R/Slay-the-Spire-data",
        "min_build": a.min_build,
        "allow_beta": bool(a.allow_beta),
        "seen_runs": seen_files,
        "unique_play_ids": len(by_id),
        "duplicates": duplicates,
        "dropped": dict(reasons),
        "kept": len(kept),
        "by_source": dict(source_counts),
        "by_character": dict(Counter(r.get("character_chosen") for r in kept)),
        "by_ascension": {str(k): v for k, v in sorted(Counter(int(r.get("ascension_level") or 0) for r in kept).items())},
        "victories": sum(bool(r.get("victory")) for r in kept),
        "silent": len(silence),
        "silent_wins": sum(bool(r.get("victory")) for r in silence),
        "silent_a20": len(silent_a20),
        "silent_a20_wins": sum(bool(r.get("victory")) for r in silent_a20),
        "silent_a20_heart_wins": sum(bool(r.get("victory")) and r.get("floor_reached") == 57 for r in silent_a20),
        "date_min": min((int(r.get("timestamp") or 0) for r in kept), default=0),
        "date_max": max((int(r.get("timestamp") or 0) for r in kept), default=0),
        "outputs": {
            all_path.name: {"rows": len(kept), "sha256": sha256(all_path)},
            silent_path.name: {"rows": len(silent_a20), "sha256": sha256(silent_path)},
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "outputs"}, ensure_ascii=False, indent=1))
    print(f"wrote {all_path} ({len(kept)}) and {silent_path} ({len(silent_a20)})", flush=True)


if __name__ == "__main__":
    main()
