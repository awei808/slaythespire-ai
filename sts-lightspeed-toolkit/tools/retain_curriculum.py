"""Build a Well-Laid Plans / power-card retain curriculum and scripted RETAIN labels.

    python tools/retain_curriculum.py --out-scenarios data/sts_human/wlp_power_scenarios.jsonl \
        --out-select runs/card_select_wlp

For each Silent power (and a few mixed power decks) this writes fair A20 combat scenarios with WLP + two copies of
the power + the starter basics.  A scripted policy plays WLP, deliberately holds the power, ends the turn, and at the
RETAIN screen labels the highest-priority cards (powers/utility first, basics last).  The select dataset has the raw
observation/mask plus labels.jsonl (task="retain", best=[choice slots], script=true), ready for train.py's select
head / policy BC.
"""
import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "bindings"))
sys.path.insert(0, str(ROOT / "examples" / "silent_a20"))

from agent import ACT_CHOICE, block  # noqa: E402
from sts_rl import N_ACTIONS, native  # noqa: E402

ACT_END_TURN = 80
ACT_CONFIRM = N_ACTIONS - 1
TASK_RETAIN = 22
CARD = {n: i for i, n in enumerate(native.CARD_NAMES)}
RELIC = {n: i for i, n in enumerate(native.RELIC_NAMES)}
ENC = {n: i for i, n in enumerate(native.ENCOUNTER_NAMES)}
ROOM = {"MONSTER": 4, "ELITE": 3, "BOSS": 6}

STRIKE, DEFEND = native.CARD_IDS.index("Strike_G"), native.CARD_IDS.index("Defend_G")
SURVIVOR, NEUTRALIZE = CARD["Survivor"], CARD["Neutralize"]
WLP = CARD["Well-Laid Plans"]

POWERS = [
    "Footwork", "Noxious Fumes", "Caltrops", "After Image", "Infinite Blades", "Tools of the Trade",
    "Accuracy", "Envenom", "Wraith Form", "A Thousand Cuts",
]
MIXED = [
    ("Footwork", "Noxious Fumes"),
    ("Caltrops", "After Image"),
    ("Infinite Blades", "Accuracy"),
    ("Well-Laid Plans", "Footwork", "Noxious Fumes"),
]
ENCOUNTERS = [("Cultist", "MONSTER", 6), ("Jaw Worm", "MONSTER", 7), ("Gremlin Gang", "MONSTER", 9)]

# Higher is more worth retaining.  Basics are 0, so a hand of only basics yields an empty retain label (skipped).
PRIORITY = {
    "Well-Laid Plans": 100, "Wraith Form": 96, "Footwork": 92, "Noxious Fumes": 92, "After Image": 90,
    "Caltrops": 88, "Infinite Blades": 84, "Tools of the Trade": 84, "Accuracy": 80, "Envenom": 80,
    "A Thousand Cuts": 84, "Catalyst": 88, "Burst": 84, "Corpse Explosion": 78,
    "Backflip": 64, "Leg Sweep": 64, "Piercing Wail": 60, "Acrobatics": 58, "Calculated Gamble": 54,
    "Tactician": 54, "Reflex": 52, "Escape Plan": 48, "Prepared": 42, "Blur": 50, "Dodge and Roll": 50,
    "Deadly Poison": 58, "Bouncing Flask": 54, "Poisoned Stab": 44, "Terror": 50,
    "Strike": 0, "Defend": 0, "Survivor": 8, "Neutralize": 8, "Ascender's Bane": 0,
}


def base(name):
    s = str(name or "")
    return s[:-1] if s.endswith("+") else s


def seed_for(*parts):
    h = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return max(1, int.from_bytes(h, "little"))


def deck(powers, strikes=3, defends=3):
    d = [[STRIKE, 0]] * strikes + [[DEFEND, 0]] * defends + [[SURVIVOR, 0], [NEUTRALIZE, 0]]
    d.append([WLP, 0])
    for p in powers:
        for _ in range(2):
            d.append([CARD[p], 0])
    return d


def scenario(seed, powers, enc, room, target, focus):
    return {"seed": int(seed), "ascension": 20, "modifier": 0, "floor": 1, "act": 1,
            "hp": 70, "max_hp": 70, "gold": 0, "character": "SILENT", "room": ROOM[room],
            "encounter": ENC[enc], "deck": deck(powers), "relics": [[RELIC["Ring Of The Snake"], 0]],
            "potions": [], "human_hp_loss": float(target), "human_potions": 0,
            "source": "wlp_power", "focus": focus}


def hand_rows(obs):
    h = block(torch.as_tensor(np.asarray(obs)[None], dtype=torch.float32), "hand")[0].numpy()
    out = []
    for slot in range(h.shape[0]):
        cid = int(h[slot, 0])
        if cid > 0:
            out.append((slot, base(native.CARD_NAMES[cid - 1]), bool(h[slot, 4])))
    return out


def play(env, name):
    for slot, card, target in hand_rows(env.observe()):
        if card == name:
            for t in ([0] if target else [None]):
                a = slot * 5 + (0 if t is None else t)
                if env.is_valid(a):
                    return a
    return None


def task_of(obs):
    return int(round(float(obs[26]))), int(round(float(obs[27])))


def script_choice(obs):
    """Return (choice_indices, cards, priorities) for the RETAIN screen, highest priority first."""
    o = np.asarray(obs)
    task, pick = task_of(o)
    if task != TASK_RETAIN:
        return [], [], []
    # The choices on a RETAIN screen are the hand cards; the choice row's index is the action slot.
    import sts_rl.obs as O
    d = O.decode(o)
    cand = []
    for c in d.get("choices", ()):
        if c.get("kind") == "CARD":
            name = base(c.get("what"))
            cand.append((PRIORITY.get(name, 1), c["index"], name))
    cand.sort(reverse=True)
    n = max(0, min(pick, len(cand)))
    top = [x for x in cand[:n] if x[0] >= 40]   # powers / real utility only; do not teach retaining basics
    return [x[1] for x in top], [x[2] for x in top], [x[0] for x in top]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-scenarios", default=str(ROOT.parent / "data" / "sts_human" / "wlp_power_scenarios.jsonl"))
    ap.add_argument("--out-select", default=str(ROOT / "runs" / "card_select_wlp"))
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--max-turns", type=int, default=20)
    a = ap.parse_args()

    scen_rows, states, labels = [], [], []
    gid = 0
    combos = [(p,) for p in POWERS] + list(MIXED)
    for combo in combos:
        focus = "+".join(combo)
        for enc, room, target in ENCOUNTERS:
            gid += 1
            for i in range(a.seeds):
                s = scenario(seed_for("wlp", focus, enc, i), combo, enc, room, target, focus)
                s["run"] = gid
                scen_rows.append(s)
                env = native.Env()
                env.start_combat(s)
                wlp_played = False
                captured = False
                for _ in range(a.max_turns * 8):
                    if env.done or captured:
                        break
                    o = np.asarray(env.observe())
                    task, pick = task_of(o)
                    if task == TASK_RETAIN:
                        picks, cards, prio = script_choice(o)
                        if picks:
                            states.append((np.asarray(o, dtype=np.float32), np.asarray(env.mask(), dtype=np.uint8)))
                            labels.append({"seed": s["seed"], "task": "retain", "pick_count": pick,
                                           "valid": [i for i in range(64) if env.mask()[ACT_CHOICE + i]
                                                     and (ACT_CHOICE + i) < ACT_CONFIRM],
                                           "best": picks, "cards": cards, "priority": prio,
                                           "script": True, "focus": focus})
                            captured = True
                            break
                        # no high-value card: confirm with nothing retained
                        if not env.step(ACT_CONFIRM):
                            break
                        continue
                    # Play WLP when possible; otherwise hold the power and play a basic/defend.
                    act = None
                    if not wlp_played:
                        act = play(env, "Well-Laid Plans")
                        if act is not None:
                            wlp_played = True
                    if act is None:
                        for name in ("Defend", "Survivor", "Neutralize", "Strike"):
                            act = play(env, name)
                            if act is not None:
                                break
                    if act is None:
                        act = ACT_END_TURN
                    if not env.step(act):
                        break
    out = Path(a.out_scenarios)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in scen_rows), encoding="utf-8")
    d = Path(a.out_select)
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "select_states.npz",
                        obs=np.stack([x[0] for x in states]), mask=np.stack([x[1] for x in states]))
    (d / "labels.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in labels),
                                    encoding="utf-8")
    print(f"wrote {len(scen_rows)} scenarios to {out}; {len(states)} RETAIN screens to {d}")


if __name__ == "__main__":
    main()
