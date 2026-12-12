"""Run one model on fixed A20 seeds and dump each episode with a per-step behaviour trace.

    python tools/behavior_eval.py --weights runs/.../weights.pt --seeds-file /tmp/d300.txt \
        --out pack/behavior_v2_40m.jsonl

The normal eval.py episode dict has card offers, cards added/removed, upgrades and the path, but not which card was
played or which campfire option was chosen.  This script keeps those two traces while the policy runs, then attaches
them to the finished episode as ``trace``:
  plays / powers / power_floors / campfire / campfire_floor / rooms / shop_choices.
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "bindings"))
sys.path.insert(0, str(ROOT / "examples" / "silent_a20"))

from agent import no_unpick, token_keep  # noqa: E402
from eval import load_agent  # noqa: E402
from sts_rl import RewardConfig, StsVecEnv, native  # noqa: E402
from sts_rl.obs import decode, describe_action  # noqa: E402


def base(name):
    s = str(name or "")
    s = re.sub(r"\+\d*$", "", s)
    s = re.sub(r"_(G|R|B|P)$", "", s)
    return s


def power_cards():
    """Card names whose simulator type is POWER, from Cards.h cardTypes[] paired with native.CARD_NAMES."""
    text = (ROOT / "sim" / "include" / "constants" / "Cards.h").read_text(encoding="utf-8")
    m = re.search(r"cardTypes\[\]\s*=\s*\{(.*?)\};", text, re.S)
    names = list(native.CARD_NAMES)
    if not m:
        print("warning: cardTypes[] not found; power set empty", flush=True)
        return set()
    types = [x.strip().replace("CardType::", "").strip() for x in m.group(1).split(",") if x.strip()]
    if len(types) != len(names):
        print(f"warning: cardTypes {len(types)} != CARD_NAMES {len(names)}; power set empty", flush=True)
        return set()
    return {base(n) for n, t in zip(names, types) if t == "POWER"}


def new_trace():
    return {"plays": collections.Counter(), "powers": collections.Counter(),
            "power_floors": collections.Counter(), "campfire": collections.Counter(),
            "campfire_floor": collections.Counter(), "rooms": collections.Counter(),
            "shop_choices": collections.Counter()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--seeds-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N seeds (0 = all)")
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-compact", action="store_true")
    a = ap.parse_args()

    dev = torch.device(a.device)
    agent, step = load_agent(Path(a.weights), dev)
    agent.eval()
    powers = power_cards()
    seeds = []
    for line in open(a.seeds_file, encoding="utf-8"):
        line = line.split("#", 1)[0].strip()
        if line:
            seeds.append(int(line))
    if a.limit:
        seeds = seeds[:a.limit]
    n = len(seeds)
    print(f"{a.weights} step {step}: {n} seeds, {len(powers)} power cards, device {dev}", flush=True)

    env = StsVecEnv(n=n, ascension=20, characters="silent", max_steps=a.max_steps,
                    reward=RewardConfig(), stats=None, archive=None)
    obs, info = env.reset_seeds(seeds)
    traces = [new_trace() for _ in range(n)]
    seen = set()
    out = open(a.out, "w", encoding="utf-8")
    steps = 0
    while len(seen) < n and steps < 20000:
        o = torch.as_tensor(np.asarray(obs), device=dev)
        m = no_unpick(o, torch.as_tensor(np.asarray(info["mask"]), dtype=torch.bool, device=dev))
        keep = None if a.no_compact else token_keep(o)
        with torch.no_grad():
            dist, _ = agent.dist_value(o, m, keep=keep)
        act = dist.logits.argmax(-1).cpu().numpy()
        arr = np.asarray(obs)
        for i in range(n):
            if i in seen:
                continue
            ai = int(act[i])
            d = decode(arr[i])
            tr = traces[i]
            tr["rooms"][d.get("room")] += 1
            if d.get("screen") == "REST" and ai >= native.ACT_CHOOSE:
                idx = ai - native.ACT_CHOOSE
                ch = next((c for c in d.get("choices", ()) if c["index"] == idx), None)
                opt = None
                if ch and ch.get("what", "").startswith("option "):
                    opt = int(ch["what"].split()[-1])
                tr["campfire"][opt] += 1
                tr["campfire_floor"][(d.get("act"), d.get("floor"), opt)] += 1
            if native.ACT_PLAY <= ai < native.ACT_POTION:
                desc = describe_action(arr[i], ai)
                if desc.startswith("play "):
                    card = base(desc[5:].split(" ->")[0].strip())
                    tr["plays"][card] += 1
                    if card in powers:
                        tr["powers"][card] += 1
                        tr["power_floors"][(d.get("act"), d.get("floor"), card)] += 1
            if d.get("screen") == "SHOP" and ai >= native.ACT_CHOOSE:
                idx = ai - native.ACT_CHOOSE
                ch = next((c for c in d.get("choices", ()) if c["index"] == idx), None)
                if ch:
                    tr["shop_choices"][ch.get("what")] += 1
        obs, _, _, _, info = env.step(act)
        for ep in info["episodes"]:
            slot = int(ep["slot"])
            if slot in seen:
                continue
            seen.add(slot)
            ep["trace"] = {k: {str(kk): vv for kk, vv in v.items()} for k, v in traces[slot].items()}
            out.write(json.dumps(ep, ensure_ascii=False, default=str) + "\n")
            traces[slot] = new_trace()
        steps += 1
        if steps % 20 == 0:
            print(f"step {steps}: {len(seen)}/{n} episodes", flush=True)
    out.close()
    print(f"wrote {len(seen)} episodes to {a.out}", flush=True)


if __name__ == "__main__":
    main()
