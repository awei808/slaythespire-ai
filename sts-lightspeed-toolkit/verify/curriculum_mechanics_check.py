"""CPU tightness gate for the single-mechanic enemy curriculum.

For every scenario in data/sts_human/synthetic_mechanic_v1.jsonl:

1. correct line: deterministic beam-search line wins with HP loss <= 3 and the intended enemy
   mechanic is actually observed in the fight (status / slime split);
2. wrong line: 5 random legal-action runs average >3 HP loss with at least 3/5 bad runs;
3. the measured correct-line HP loss is written back to ``human_hp_loss`` with --write-losses.

    python verify/curriculum_mechanics_check.py
    python verify/curriculum_mechanics_check.py --write-losses
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "bindings"))
sys.path.insert(0, str(ROOT / "examples" / "silent_a20"))
import curriculum_v31_check as C  # noqa: E402
from sts_rl import native  # noqa: E402

DEFAULT_FILE = ROOT.parent / "data" / "sts_human" / "synthetic_mechanic_v1.jsonl"
ACT_END = native.ACT_END_TURN
L = native.OBS_LAYOUT
MO_OFF, MO_ROWS, MO_W = L["monsters"]
STATUS_BY_MECHANIC = {
    "thorns": "THORNS", "curl_up": "CURL_UP", "enrage": "ENRAGE",
    "spore_cloud": "SPORE_CLOUD", "mode_shift": "MODE_SHIFT", "ritual": "RITUAL",
    "thievery": "THIEVERY", "asleep": "ASLEEP", "metallicize": "METALLICIZE",
}


def monster_state(obs):
    mon = np.asarray(obs[MO_OFF:MO_OFF + MO_ROWS * MO_W], np.float64).reshape(MO_ROWS, MO_W)
    alive = (mon[:, 0] > 0) & (mon[:, 4] < 0.5)
    statuses = set()
    for i in np.flatnonzero(alive):
        for k in range(MO_W - native.MONSTER_BASE):
            if mon[i, native.MONSTER_BASE + k] > 0:
                statuses.add(native.MONSTER_STATUS_NAMES[k])
    return int(alive.sum()), statuses


def replay_mechanic(row, actions):
    env = native.Env()
    env.start_combat(row)
    mech = row["mechanic"]
    init_alive, init_status = monster_state(env.observe())
    statuses = set(init_status)
    max_alive = init_alive
    for action in actions:
        if env.done:
            break
        if not env.step(int(action)):
            return {"win": False, "hp_loss": None, "failure": f"invalid action {action}", "mechanic_seen": False}
        obs = np.asarray(env.observe())
        alive, st = monster_state(obs)
        max_alive = max(max_alive, alive)
        statuses |= st
    if not env.done:
        return {"win": False, "hp_loss": None, "failure": "timeout", "mechanic_seen": False}
    final_hp = int(round(float(np.asarray(env.observe())[0])))
    hp_loss = max(0, int(row["hp"]) - final_hp)
    if mech == "split":
        seen = max_alive > init_alive
    else:
        seen = STATUS_BY_MECHANIC[mech] in statuses
    return {"win": bool(env.won), "hp_loss": hp_loss, "steps": int(env.steps),
            "mechanic_seen": bool(seen), "statuses": sorted(statuses), "failure": None}


def evaluate_row(row, seeds=5, width=8):
    base = C.beam_line(row, width=width, max_steps=260)
    res = replay_mechanic(row, base["actions"])
    random = [C.play_random(row, 1000 + i) for i in range(seeds)]
    rhs = [r["hp_loss"] if r["hp_loss"] is not None else int(row["hp"]) for r in random]
    rand_mean = sum(rhs) / len(rhs)
    rand_bad = sum((not r["win"]) or (r["hp_loss"] is not None and r["hp_loss"] > 3) for r in random)
    base_ok = bool(res["win"] and res["hp_loss"] is not None and res["hp_loss"] <= 3
                   and res["mechanic_seen"])
    random_tight = rand_mean > 3 and rand_bad >= 3
    return {"mechanic": row["mechanic"], "tag": row.get("tag"), "encounter": native.ENCOUNTER_NAMES[row["encounter"]],
            "hp": row["hp"], "seed": row["seed"], "base_win": res["win"], "base_hp": res["hp_loss"],
            "steps": res.get("steps"), "mechanic_seen": res["mechanic_seen"], "base_failure": res.get("failure"),
            "random_mean": round(rand_mean, 2), "random_hp": rhs, "random_bad": rand_bad,
            "base_ok": base_ok, "random_tight": random_tight, "tight": base_ok and random_tight,
            "label": row.get("human_hp_loss"), "label_mismatch": res["hp_loss"] != row.get("human_hp_loss")}


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?", default=str(DEFAULT_FILE))
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--require-tight", type=float, default=0.90)
    ap.add_argument("--write-losses", action="store_true")
    a = ap.parse_args()
    path = Path(a.file)
    rows = load(path)
    totals, records = Counter(), []
    for i, row in enumerate(rows):
        rec = evaluate_row(row, seeds=a.seeds, width=a.width)
        records.append(rec)
        totals["scenes"] += 1
        totals["base_ok"] += int(rec["base_ok"])
        totals["tight"] += int(rec["tight"])
        totals["mechanic_seen"] += int(rec["mechanic_seen"])
        totals["random_all_bad"] += int(rec["random_bad"] == a.seeds)
        totals["label_mismatch"] += int(bool(rec["label_mismatch"]))
        if a.write_losses and rec["base_hp"] is not None and rec["mechanic_seen"]:
            row["human_hp_loss"] = float(rec["base_hp"])
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    if a.write_losses:
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tight_frac = totals["tight"] / max(1, totals["scenes"])
    print(f"SUMMARY scenes={totals['scenes']} base_ok={totals['base_ok']} mechanic_seen={totals['mechanic_seen']} "
          f"tight={totals['tight']} tight_frac={tight_frac:.3f} random_all_bad={totals['random_all_bad']} "
          f"label_mismatch={totals['label_mismatch']}")
    raise SystemExit(0 if totals["base_ok"] == totals["scenes"] and tight_frac >= a.require_tight else 1)


if __name__ == "__main__":
    main()
