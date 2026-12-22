"""Step-by-step Slay the Spire session for a human (or model) policy, driven from the shell.

    python tools/ai_play.py new  --out runs/ai_play/game1 --seed 123 --ascension 20
    python tools/ai_play.py show --out runs/ai_play/game1
    python tools/ai_play.py act  --out runs/ai_play/game1 --action 17
    python tools/ai_play.py undo --out runs/ai_play/game1

The session is stored as ``session.json`` (seed, ascension, the chosen actions).  Every command
replays those actions from the seed, so the state is always exactly the recorded game; no
process has to stay alive.  ``act`` appends one action, ``show`` only renders, ``undo`` drops
the last one.  When the run ends, the full episode (with its replayable action list) is written
to ``run.json`` and ``done`` is set.  A human-readable trace goes to ``log.txt``.

Replay the finished run:  python -m sts_rl.replay <out>/run.json --log
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "bindings"))
sys.path.insert(0, str(ROOT / "examples" / "silent_a20"))

from sts_rl import RewardConfig, StsVecEnv, describe_action, render  # noqa: E402


def session_path(out):
    return Path(out) / "session.json"


def load(out):
    p = session_path(out)
    if not p.is_file():
        raise SystemExit(f"no session at {p}; start one with 'new'")
    return json.loads(p.read_text(encoding="utf-8"))


def save(out, s):
    session_path(out).write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")


def trace(out, text):
    with open(Path(out) / "log.txt", "a", encoding="utf-8") as f:
        f.write(text.rstrip() + "\n")


def replay(s):
    """Rebuild the exact state after the recorded actions. Returns (env, obs_row, mask_row, ended_ep)."""
    env = StsVecEnv(n=1, ascension=s["ascension"], characters="silent", max_steps=0,
                    reward=RewardConfig(), stats=None, archive=None)
    obs, info = env.reset_seeds([s["seed"]])
    ended = None
    for a in s["actions"]:
        obs, _, term, trunc, info = env.step(np.asarray([a], dtype=np.int32))
        if term[0] or trunc[0]:
            ended = info["episodes"][0]
            break
    return env, obs[0], info["mask"][0], ended


def view(obs, mask, s, out, note=""):
    head = f"--- {out}  seed {s['seed']}  A{s['ascension']}  actions {len(s['actions'])}"
    if note:
        head += f"  ({note})"
    text = head + "\n" + render(obs, mask)
    print(text)
    trace(out, text)


def cmd_new(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s = {"seed": int(a.seed), "ascension": int(a.ascension), "actions": [], "done": False}
    save(out, s)
    obs, mask, _ = replay(s)[1:]
    trace(out, f"=== new game seed {s['seed']} A{s['ascension']}")
    view(obs, mask, s, out)


def cmd_show(a):
    s = load(a.out)
    if s.get("done"):
        run = json.loads((Path(a.out) / "run.json").read_text(encoding="utf-8"))
        print(f"--- {a.out}: finished  won={run.get('won')}  floor {run.get('floor')}  "
              f"death {run.get('death')}  actions {len(s['actions'])}")
        return
    obs, mask, _ = replay(s)[1:]
    view(obs, mask, s, a.out)


def cmd_act(a):
    out = Path(a.out)
    s = load(out)
    if s.get("done"):
        raise SystemExit("this run is over; start a new session")
    seq = [int(x) for x in str(a.action).split(",") if x.strip()]
    for action in seq:
        _, obs, mask, _ = replay(s)
        if not (0 <= action < len(mask)) or not mask[action]:
            valid = np.flatnonzero(mask)
            raise SystemExit(f"action {action} is not valid; valid: {valid.tolist()}")
        desc = describe_action(obs, action)
        s["actions"].append(action)
        env, obs2, mask2, ended = replay(s)
        if ended is not None:
            s["done"] = True
            (out / "run.json").write_text(json.dumps(ended, ensure_ascii=False), encoding="utf-8")
            save(out, s)
            trace(out, f"action {action}: {desc}  ==> RUN OVER won={ended.get('won')} floor {ended.get('floor')} "
                       f"death {ended.get('death')}  ({len(s['actions'])} actions)")
            print(f"action {action}: {desc}\nRUN OVER  won={ended.get('won')}  floor {ended.get('floor')}  "
                  f"death {ended.get('death')}\nrun saved to {out / 'run.json'}  ({len(s['actions'])} actions)")
            return
        save(out, s)
        trace(out, f"action {action}: {desc}")
        obs, mask = obs2, mask2
    view(obs, mask, s, out, note=f"after {seq}")


def cmd_undo(a):
    out = Path(a.out)
    s = load(out)
    if s.get("done"):
        s["done"] = False
        (out / "run.json").unlink(missing_ok=True)
    if not s["actions"]:
        raise SystemExit("nothing to undo")
    dropped = s["actions"].pop()
    save(out, s)
    obs, mask, _ = replay(s)[1:]
    view(obs, mask, s, out, note=f"undid action {dropped}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("new")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--ascension", type=int, default=20)
    p.set_defaults(fn=cmd_new)
    for name, fn in (("show", cmd_show), ("undo", cmd_undo)):
        q = sub.add_parser(name)
        q.add_argument("--out", required=True)
        q.set_defaults(fn=fn)
    q = sub.add_parser("act")
    q.add_argument("--out", required=True)
    q.add_argument("--action", required=True, help="one action, or a comma list of actions to apply in order")
    q.set_defaults(fn=cmd_act)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
