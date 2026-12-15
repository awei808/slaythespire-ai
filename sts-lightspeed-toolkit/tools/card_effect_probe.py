"""Counterfactual card-effect probe on the fair single-card/relic scenarios.

For every held-out test scenario, find the card the deck was built around (two copies, non-starter) and build a
control scenario with those two copies replaced by Strike_G.  Run the model on both; a model that understands the
card should lose less HP / pass4 more with the card than with the blank replacement.

    python tools/card_effect_probe.py --weights runs/v2_single_card_fair_2m/best.pt \
        --data data/sts_human/synthetic_single_card_relic_fair.jsonl --out runs/card_effect_probe.json

The test split is the same seeded 80/10/10 split used by train_combat.py (seed 0).
"""
import argparse
import copy
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "bindings"))
sys.path.insert(0, str(ROOT / "examples" / "silent_a20"))

from agent import EmbedAgent  # noqa: E402
from combat_env import CombatEnv, load_scenarios  # noqa: E402
from train_combat import evaluate, split_runs  # noqa: E402
from sts_rl import native  # noqa: E402

STARTER = {"Strike", "Strike_G", "Defend", "Defend_G", "Survivor", "Neutralize", "AscendersBane"}


def load_agent(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    agent = EmbedAgent(**ck["model"]).to(device)
    agent.load_state_dict(ck["agent"])
    agent.eval()
    return agent


def target_card(row):
    deck = row.get("deck") or []
    counts = Counter(int(x[0]) for x in deck if isinstance(x, (list, tuple)) and len(x) >= 2)
    for cid, n in counts.items():
        # Scenario decks carry raw enum ids (CARD_NAMES[raw]); observation ids would be raw + 1.
        if n < 2 or not (0 < cid < len(native.CARD_NAMES)):
            continue
        name = native.CARD_NAMES[cid]
        if name not in STARTER:
            return cid, name
    return None, None


def blank(row, cid, strike_id):
    r = copy.deepcopy(row)
    deck = []
    for x in r.get("deck") or []:
        if isinstance(x, (list, tuple)) and len(x) >= 2 and int(x[0]) == cid:
            deck.append([strike_id, 0])
        else:
            deck.append(x)
    r["deck"] = deck
    return r


def run(agent, rows, device):
    env = CombatEnv(rows, n=min(32, len(rows)), threads=8, max_steps=200, record=True)
    evaluate(agent, env, device, greedy=True, compact=True)
    out = {}
    for m in env.metrics:
        out[int(m[0])] = {"pass4": bool(m[8]), "hp_loss": float(m[6]), "won": bool(m[1]),
                          "human_hp_loss": float(m[7])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="comma-separated checkpoints")
    ap.add_argument("--data", default=str(ROOT.parent / "data" / "sts_human" / "synthetic_single_card_relic_fair.jsonl"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--split", choices=("test", "all"), default="test",
                    help="test = seeded 80/10/10 run split; all = every card scenario (relics skipped)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    device = torch.device(a.device)

    rows = load_scenarios(a.data)
    tr, _, te = split_runs(rows)
    train_runs = {int(r.get("run", -1)) for r in tr}
    use = te if a.split == "test" else rows
    # Blank with Silent Strike_G, not the first generic Strike entry (Strike_B).
    strike_id = next((i for i, name in enumerate(native.CARD_NAMES) if name == "Strike_G"),
                     next((i for i, name in enumerate(native.CARD_NAMES) if name == "Strike"), None))
    if strike_id is None:
        raise SystemExit("no Strike card in native.CARD_NAMES")
    test = []
    ctrl = []
    cards = []
    seen = []
    for row in use:
        cid, name = target_card(row)
        if cid is None:
            continue
        test.append(row)
        cards.append(name)
        seen.append(int(row.get("run", -1)) in train_runs)
        ctrl.append(blank(row, cid, strike_id))
    print(f"{a.split} scenarios {len(test)} (cards {len(set(cards))}, seen {sum(seen)}/{len(seen)})", flush=True)

    result = {}
    for w in [x.strip() for x in a.weights.split(",") if x.strip()]:
        agent = load_agent(w, device)
        print(f"run {w}", flush=True)
        with torch.no_grad():
            with_card = run(agent, test, device)
            without = run(agent, ctrl, device)
        by = defaultdict(lambda: {"n": 0, "seen": 0, "pass_with": 0, "pass_without": 0,
                                  "hp_with": 0.0, "hp_without": 0.0})
        for j, name in enumerate(cards):
            if j not in with_card or j not in without:
                continue
            b = by[name]
            b["n"] += 1
            b["seen"] += int(seen[j])
            b["pass_with"] += int(with_card[j]["pass4"])
            b["pass_without"] += int(without[j]["pass4"])
            b["hp_with"] += with_card[j]["hp_loss"]
            b["hp_without"] += without[j]["hp_loss"]
        for name, b in by.items():
            n = b["n"]
            b["pass_with"] /= n
            b["pass_without"] /= n
            b["hp_with"] /= n
            b["hp_without"] /= n
            b["delta_pass4"] = b["pass_with"] - b["pass_without"]
            b["delta_hp"] = b["hp_without"] - b["hp_with"]
        overall = {
            "n": len(with_card),
            "pass4_with": float(np.mean([v["pass4"] for v in with_card.values()])),
            "pass4_without": float(np.mean([v["pass4"] for v in without.values()])),
            "hp_with": float(np.mean([v["hp_loss"] for v in with_card.values()])),
            "hp_without": float(np.mean([v["hp_loss"] for v in without.values()])),
        }
        result[w] = {"overall": overall, "by_card": dict(sorted(by.items()))}
        print(f"  overall pass4 {overall['pass4_with']:.3f} vs {overall['pass4_without']:.3f}, "
              f"HP {overall['hp_with']:.2f} vs {overall['hp_without']:.2f}", flush=True)
        for name, b in sorted(by.items()):
            print(f"  {name:20s} n={b['n']:3d} seen={b['seen']:3d} pass4 {b['pass_with']:.2f} vs {b['pass_without']:.2f} "
                  f"(delta {b['delta_pass4']:+.2f}) HP {b['hp_with']:.2f} vs {b['hp_without']:.2f}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
        print("wrote", a.out)


if __name__ == "__main__":
    main()
