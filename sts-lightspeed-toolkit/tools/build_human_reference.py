#!/usr/bin/env python3
"""Build the post-2020-11-30 Silent A20 human reference table.

Input is the clean run JSONL from ``tools/import_human_runs.py``.  Only Silent A20 heart
wins (``victory`` and ``floor_reached == 57``) are used, matching the old ``r_human_hp``
reference:

  * ``hp_by_floor``: mean ``current_hp / max_hp`` for floors 1..56;
  * ``encounter_act``: mean ``damage / max_hp`` per (enemy string, act), plus the
    number of observed fights and mean turns; only groups with >=10 fights are kept;
  * ``act``: the same average over all fights in each act.

Output JSON is small enough to keep in the repo and is consumed by configs / ai_fights.
"""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "examples" / "silent_a20"))
sys.path.insert(0, str(ROOT / "bindings"))

import human_fights as hf  # noqa: E402


def act_of(floor):
    return 1 if floor <= 17 else 2 if floor <= 34 else 3 if floor <= 52 else 4


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="clean human runs JSONL")
    ap.add_argument("--out", required=True, help="output reference JSON")
    ap.add_argument("--min-encounter", type=int, default=10)
    a = ap.parse_args()
    runs = load(a.runs)
    wins = [r for r in runs
            if r.get("character_chosen") == "THE_SILENT"
            and r.get("ascension_level") == 20
            and r.get("victory") and r.get("floor_reached") == 57]
    if not wins:
        raise SystemExit("no Silent A20 heart wins")

    hp_sum = [0.0] * 56
    hp_n = [0] * 56
    for r in wins:
        hp = r.get("current_hp_per_floor") or []
        mh = r.get("max_hp_per_floor") or []
        for i in range(min(56, len(hp), len(mh))):
            if mh[i] and hp[i] is not None and hp[i] >= 0:
                hp_sum[i] += float(hp[i]) / float(mh[i])
                hp_n[i] += 1
    hp_by_floor = [round(hp_sum[i] / hp_n[i], 4) for i in range(56)]
    hp_floor_n = hp_n

    by = defaultdict(list)
    act_all = defaultdict(list)
    turns = defaultdict(list)
    for r in wins:
        hp = r.get("current_hp_per_floor") or []
        mh = r.get("max_hp_per_floor") or []
        for d in r.get("damage_taken") or []:
            f = int(d.get("floor") or 0)
            act = act_of(f)
            m = int(mh[f - 2]) if 2 <= f <= len(mh) + 1 else int(mh[0]) if mh else 0
            if m <= 0:
                continue
            frac = max(0.0, min(1.0, float(d.get("damage", 0)) / m))
            key = (hf.norm(d.get("enemies")), act)
            by[key].append(frac)
            act_all[act].append(frac)
            turns[key].append(float(d.get("turns", 0)))
    encounter_act = {}
    for (name, act), vals in sorted(by.items()):
        if len(vals) < a.min_encounter:
            continue
        encounter_act[f"{name}|{act}"] = {
            "encounter": name,
            "act": act,
            "n": len(vals),
            "damage_frac": round(sum(vals) / len(vals), 4),
            "turns": round(sum(turns[(name, act)]) / len(vals), 2),
        }
    act = {str(k): {"n": len(v), "damage_frac": round(sum(v) / len(v), 4)}
           for k, v in sorted(act_all.items()) if v}

    ref = {
        "schema": 1,
        "source": str(a.runs),
        "source_sha256": sha256(a.runs),
        "min_build": "2020-11-30",
        "character": "THE_SILENT",
        "ascension": 20,
        "runs": len(runs),
        "wins": len(wins),
        "hp_by_floor": hp_by_floor,
        "hp_floor_n": hp_floor_n,
        "encounter_act": encounter_act,
        "act": act,
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ref, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wins {len(wins)} hp_by_floor {len(hp_by_floor)} "
          f"encounters {len(encounter_act)} -> {out}", flush=True)
    print("hp_by_floor", hp_by_floor, flush=True)
    print("act", act, flush=True)


if __name__ == "__main__":
    main()
