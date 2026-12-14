"""Estimate how tightly the v3 curriculum punishes bad play.

The scripted line is the intended solution.  A loose scenario still wins with 0/low loss under random legal actions;
a tight scenario loses HP or the fight when the focus/payoff is not played.  This is a diagnostic, not a trainer.
"""
import argparse
import collections
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bindings"), str(ROOT / "build" / "core" / "Release"), str(ROOT / "verify")]
from sts_rl import native  # noqa: E402
from sts_rl.obs import decode  # noqa: E402
import curriculum_v3_check as C  # noqa: E402


def finish(env, row):
    d = decode(np.asarray(env.observe()))
    return {"win": bool(env.won), "hp_loss": max(0, int(row["hp"]) - int(d["hp"])), "steps": int(env.steps)}


def play_random(row, seed, max_steps=500):
    env = native.Env()
    env.start_combat(row)
    rng = random.Random(seed)
    for _ in range(max_steps):
        if env.done:
            return finish(env, row)
        obs = np.asarray(env.observe())
        mask = np.asarray(env.mask(), dtype=np.uint8)
        legal = np.flatnonzero(mask).tolist()
        if not legal:
            break
        d = decode(obs)
        if d.get("screen") != "BATTLE" or any(C.ACT_CHOOSE <= a < C.ACT_CONFIRM for a in legal):
            action = C.choose_screen(obs, mask)
            if action is None:
                break
        else:
            plays = [a for a in legal if a != C.ACT_END]
            action = rng.choice(plays if plays and rng.random() < 0.9 else legal)
        if not env.step(int(action)):
            break
    return finish(env, row)


def play_no_focus(row, max_steps=500):
    env = native.Env()
    env.start_combat(row)
    focus = row.get("focus")
    for _ in range(max_steps):
        if env.done:
            return finish(env, row)
        obs = np.asarray(env.observe())
        mask = np.asarray(env.mask(), dtype=np.uint8)
        legal = np.flatnonzero(mask).tolist()
        if not legal:
            break
        d = decode(obs)
        if d.get("screen") != "BATTLE" or any(C.ACT_CHOOSE <= a < C.ACT_CONFIRM for a in legal):
            action = C.choose_screen(obs, mask)
            if action is None:
                break
        else:
            options, _ = C.action_candidates(obs, mask, focus if focus in native.CARD_NAMES else None)
            options = [o for o in options if o[3].removesuffix("+") != focus]
            if options:
                action = options[0][2]
            elif mask[C.ACT_END]:
                action = C.ACT_END
            else:
                action = legal[0]
        if not env.step(int(action)):
            break
    return finish(env, row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT.parent / "data" / "sts_human"))
    ap.add_argument("--random-seeds", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "runs" / "curriculum_v3_sensitivity.jsonl"))
    a = ap.parse_args()
    names = ["synthetic_single_card_relic_v3.jsonl", "synthetic_synergy_discard_v3.jsonl",
             "synthetic_synergy_shiv_v3.jsonl", "synthetic_synergy_poison_v3.jsonl"]
    rows = []
    for name in names:
        for i, line in enumerate((Path(a.data_dir) / name).read_text(encoding="utf-8").splitlines()):
            if line.strip():
                rows.append((name, i, json.loads(line)))
    out = []
    tight = loose = 0
    for fname, idx, row in rows:
        base = C.play_one(row)
        rand = [play_random(row, 1000 + k) for k in range(max(1, a.random_seeds))]
        nof = play_no_focus(row)
        rand_win = sum(r["win"] for r in rand) / len(rand)
        rand_hp = sum(r["hp_loss"] for r in rand) / len(rand)
        # "tight" if removing the focus or playing randomly actually costs HP/loses.
        is_tight = (not nof["win"]) or nof["hp_loss"] > base["hp_loss"] + 2 or rand_hp > base["hp_loss"] + 2
        tight += int(is_tight)
        loose += int(not is_tight)
        rec = {"file": fname, "row": idx, "focus": row["focus"], "base_hp": base["hp_loss"],
               "base_win": base["win"], "random_win": rand_win, "random_hp": rand_hp,
               "no_focus_hp": nof["hp_loss"], "no_focus_win": nof["win"], "tight": is_tight}
        out.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    print(f"SUMMARY scenarios={len(out)} tight={tight} loose={loose} "
          f"loose_frac={loose / max(1, len(out)):.3f}")


if __name__ == "__main__":
    main()
