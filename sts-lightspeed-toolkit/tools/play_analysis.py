"""Per-turn combat play statistics for a checkpoint: cards played per turn, draw/cycle loops, end-turn quality.

    python tools/play_analysis.py --weights runs/silent_a20_next_3080ti/weights.pt --ascensions 0,20 --seeds 200 \
        --out runs/play_analysis_3080ti

A turn starts when the observed player turn number changes; every ACT_PLAY action is counted against it, and
END_TURN flushes the row (a battle that ends mid-turn is flushed by the caller with ``ended`` != "end_turn").
Per turn we record the plays, the hand size and energy at turn start, the zero-cost plays, the longest run of
one repeated card and the actual card sequence, so "10+ plays in a turn" can be told apart from a real loop.

Writes ``turns.jsonl`` (one row per turn), ``runs.jsonl`` (one row per run) and ``summary.json`` to ``--out``.
"""
import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "examples" / "silent_a20"))
sys.path.insert(0, str(ROOT / "bindings"))

from agent import EmbedAgent, no_unpick, token_keep  # noqa: E402
from sts_rl import RewardConfig, StsVecEnv, native  # noqa: E402
from sts_rl.seeds import run_seed, seed_string  # noqa: E402

G_OFF, _, G_W = native.OBS_LAYOUT["global"]
P_OFF, _, P_W = native.OBS_LAYOUT["player"]
M_OFF, M_ROWS, M_W = native.OBS_LAYOUT["monsters"]
H_OFF, H_ROWS, H_W = native.OBS_LAYOUT["hand"]
ACT_PLAY = native.ACT_PLAY
ACT_END_TURN = native.ACT_END_TURN
PLAY_LIMIT = ACT_PLAY + H_ROWS * 5          # 50: hand slot x target
ZERO = np.zeros((), dtype=np.int64)


def load_agent(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    agent = EmbedAgent(**ck["model"]).to(device)
    agent.load_state_dict(ck["agent"])
    agent.eval()
    return agent, int(ck.get("steps", ck.get("step", 0)))


def _card(off, ob, s, h):
    cid = int(ob[s, H_OFF + h * H_W + 0])
    return native.CARD_NAMES[cid - 1] if cid > 0 else "?"


def new_slot():
    return {"turn": -1, "plays": 0, "hand0": 0, "energy0": 0, "zero": 0, "cards": [],
            "fight_idx": -1, "floor": 0, "act": 0, "mon": "", "fights": [],
            "max_plays": 0, "loop_turns": 0, "plays": 0, "turns": 0, "turns10": 0}


def run_chunk(agent, seeds, asc, mode, device, amp, compact, max_steps, out_turns, out_runs, torch_seed):
    env = StsVecEnv(n=len(seeds), ascension=asc, characters="silent", max_steps=max_steps,
                    reward=RewardConfig(), stats=None, archive=None)
    obs, info = env.reset_seeds(seeds)
    n = len(seeds)
    torch.manual_seed(torch_seed)
    st = [None] * n
    done = [False] * n
    runs_done = {}

    def flush(s, ended, ob):
        x = st[s]
        if x is None or x["turn"] < 0:
            return
        plays = x["plays"]
        left, eleft = [], 0
        if ob is not None and ended == "end_turn":
            p = ob[s, P_OFF:P_OFF + P_W]
            eleft = int(p[3])
            for h in range(H_ROWS):
                row = ob[s, H_OFF + h * H_W:H_OFF + (h + 1) * H_W]
                if int(row[0]) and int(row[3]):
                    cid = int(row[0])
                    left.append(native.CARD_NAMES[cid - 1] + ("+" if int(row[1]) else ""))
        if plays or ended == "end_turn":
            out_turns.write(json.dumps({
                "asc": asc, "mode": mode, "seed": int(seeds[s]), "seed_string": seed_string(int(seeds[s])),
                "floor": x["floor"], "act": x["act"], "mon": x["mon"], "fight": x["fight_idx"],
                "turn": x["turn"], "plays": plays, "hand0": x["hand0"], "energy0": x["energy0"],
                "zero": x["zero"], "cards": x["cards"], "ended": ended,
                "energy_left": eleft, "left": left}) + "\n")
        x["max_plays"] = max(x["max_plays"], plays)
        x["plays_total"] = x.get("plays_total", 0) + plays
        x["turns_total"] = x.get("turns_total", 0) + 1
        x["turns10"] = x.get("turns10", 0) + (plays >= 10)
        if plays >= 10:
            x["loop_turns"] += 1
        x["turn"] = -1

    while not all(done):
        o = torch.as_tensor(np.asarray(obs), device=device)
        m = no_unpick(o, torch.as_tensor(np.asarray(info["mask"]), dtype=torch.bool, device=device))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(amp and device.type == "cuda")):
            dist, _ = agent.dist_value(o, m, keep=token_keep(obs) if compact else None)
        act = dist.logits.argmax(-1) if mode == "greedy" else dist.sample()
        acts = act.cpu().numpy()
        ob = np.asarray(obs)

        for s in range(n):
            if done[s]:
                continue
            g = ob[s, G_OFF:G_OFF + G_W]
            battle = bool(g[7])
            if battle:
                p = ob[s, P_OFF:P_OFF + P_W]
                turn = int(p[4])
                if st[s] is None:
                    st[s] = new_slot()
                x = st[s]
                if x["turn"] != turn:
                    # first observation of this turn: remember its start state
                    if x["turn"] >= 0:   # a turn that never saw END_TURN (battle ended mid-turn)
                        flush(s, "no_end_turn", ob)
                    x.update(turn=turn, plays=0, zero=0, cards=[],
                             hand0=int(np.count_nonzero(ob[s, H_OFF:H_OFF + H_ROWS * H_W].reshape(H_ROWS, H_W)[:, 0])),
                             energy0=int(p[3]))
                    if x["fight_idx"] < 0 or x.get("floor") != int(g[3]):
                        # a new battle: keep one fight index per floor/act/monster signature
                        x["fight_idx"] = x["fight_idx"] + 1
                    x["floor"] = int(g[3])
                    x["act"] = int(g[4])
                    mons = ob[s, M_OFF:M_OFF + M_ROWS * M_W].reshape(M_ROWS, M_W)[:, 0]
                    names = [native.MONSTER_NAMES[int(v) - 1] for v in mons if int(v) > 0]
                    names = [nm for nm in names if not nm.startswith("INVALID")]
                    x["mon"] = "+".join(names)
                a = int(acts[s])
                if 0 <= a < PLAY_LIMIT:
                    h = a // 5
                    x["plays"] += 1
                    nm = _card(0, ob, s, h)
                    x["cards"].append(nm)
                    if int(ob[s, H_OFF + h * H_W + 2]) == 0:
                        x["zero"] += 1
                elif a == ACT_END_TURN:
                    flush(s, "end_turn", ob)
            elif st[s] is not None and st[s]["turn"] >= 0:
                flush(s, "battle_end", ob)
                st[s]["fight_idx"] = st[s]["fight_idx"]   # keep counter

        obs, _, _, _, info = env.step(acts)
        ob = np.asarray(obs)
        for ep in info["episodes"]:
            s = int(ep["slot"])
            if s in runs_done:
                continue
            done[s] = True
            runs_done[s] = True
            if st[s] is not None:
                flush(s, "death" if not ep["won"] else "battle_end", None)
            x = st[s] or new_slot()
            out_runs.write(json.dumps({
                "asc": asc, "mode": mode, "seed": int(ep["seed"]), "seed_string": seed_string(int(ep["seed"])),
                "floor": int(ep["floor"]), "won": bool(ep["won"]), "act": int(ep["act"]),
                "length": int(ep.get("length", 0)), "deck": len(ep.get("deck", ())),
                "picked": sum(1 for o in ep.get("card_offers", ()) if o.get("picked") is not None),
                "offers": len(ep.get("card_offers", ())),
                "max_plays_turn": x["max_plays"], "turns_total": x.get("turns_total", 0),
                "plays_total": x.get("plays_total", 0), "turns10": x.get("turns10", 0),
                "loops": x["loop_turns"], "fights": sum(1 for f in ep.get("path", ()) if f.get("fought")),
                "deck_list": ep.get("deck", []),
                "added": ep.get("cards_added", []), "removed": ep.get("cards_removed", []),
                "upgraded": ep.get("upgrades", []),
                "offers_list": [{"floor": o.get("floor"), "act": o.get("act"), "picked": o.get("picked") is not None}
                                for o in ep.get("card_offers", ())],
                "gold": ep.get("gold"),
                "relics_gained": ep.get("relics_gained", []),
                "potions_used": ep.get("potions_used"),
                "shops": sum(1 for f in ep.get("path", ()) if f.get("room") == "SHOP"),
                "quality": ep.get("quality"), "death": ep.get("death")}) + "\n")
            st[s] = None
    return


def summarize(turns, runs, out):
    def pct(v, q):
        v = sorted(v)
        return v[min(len(v) - 1, int(q * len(v)))] if v else 0

    res = {}
    for asc in sorted({r["asc"] for r in runs}):
        rr = [r for r in runs if r["asc"] == asc]
        tt = [t for t in turns if t["asc"] == asc]
        plays = [t["plays"] for t in tt]
        per_run_max = [r["max_plays_turn"] for r in rr]
        n_t = len(tt)
        res[f"A{asc}"] = {
            "runs": len(rr), "turns": n_t,
            "plays_per_turn_mean": round(statistics.mean(plays), 2) if plays else 0,
            "plays_per_turn_max": max(plays) if plays else 0,
            "turns_ge8": sum(p >= 8 for p in plays) / n_t if n_t else 0,
            "turns_ge10": sum(p >= 10 for p in plays) / n_t if n_t else 0,
            "turns_ge15": sum(p >= 15 for p in plays) / n_t if n_t else 0,
            "turns_ge20": sum(p >= 20 for p in plays) / n_t if n_t else 0,
            "runs_any10": sum(1 for x in per_run_max if x >= 10) / len(rr) if rr else 0,
            "runs_any15": sum(1 for x in per_run_max if x >= 15) / len(rr) if rr else 0,
            "max_plays_run_p90": pct(per_run_max, 0.9),
            "deck_mean": round(statistics.mean([r["deck"] for r in rr]), 1) if rr else 0,
            "floor_mean": round(statistics.mean([r["floor"] for r in rr]), 1) if rr else 0,
            "skip_frac": (1 - sum(r["picked"] for r in rr) / max(1, sum(r["offers"] for r in rr))) if rr else 0,
            "plays_per_fight": (sum(r["plays_total"] for r in rr) / max(1, sum(r["fights"] for r in rr))),
            "q": {k: round(sum((r["quality"] or {}).get(k, 0) for r in rr) / len(rr), 2)
                  for k in ("end_turns", "end_turn_with_plays", "missed_kill", "missed_lethal", "vuln_after_attack")}
            if rr else {},
        }
    (out / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k, v in res.items():
        print(k, json.dumps(v))
    # plays-per-turn histogram
    for asc in sorted({r["asc"] for r in runs}):
        plays = [t["plays"] for t in turns if t["asc"] == asc]
        h = Counter(min(p, 20) for p in plays)
        print(f"A{asc} plays/turn histogram: " + " ".join(f"{i}:{h.get(i, 0)}" for i in range(0, 21)))
    top = sorted(turns, key=lambda t: -t["plays"])[:25]
    for t in top:
        print(f"A{t['asc']} f{t['floor']} {t['mon'][:28]:28s} turn {t['turn']:2d} plays {t['plays']:3d} "
              f"hand0 {t['hand0']:2d} e0 {t['energy0']:2d} zero {t['zero']:2d} deck? :: "
              + " ".join(t["cards"][:24]) + (" ..." if len(t["cards"]) > 24 else ""))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--ascensions", default="0,20")
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--seed-base", type=int, default=777)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--modes", default="greedy")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--torch-seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-compact", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    device = torch.device(a.device)
    agent, step = load_agent(Path(a.weights), device)
    seeds = [run_seed(a.seed_base, i) for i in range(a.seeds)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ascensions = [int(x) for x in a.ascensions.split(",") if x.strip()]
    modes = [x.strip() for x in a.modes.split(",") if x.strip()]
    turns, runs = [], []
    with open(out / "turns.jsonl", "w", encoding="utf-8") as ft, open(out / "runs.jsonl", "w", encoding="utf-8") as fr:
        for asc in ascensions:
            for mode in modes:
                for start in range(0, len(seeds), a.chunk):
                    part = seeds[start:start + a.chunk]
                    rows_t, rows_r = [], []

                    class Sink:
                        def __init__(self, sink_list):
                            self.sink_list = sink_list

                        def write(self, line):
                            self.sink_list.append(json.loads(line))

                    run_chunk(agent, part, asc, mode, device, not a.no_amp, not a.no_compact,
                              a.max_steps, Sink(rows_t), Sink(rows_r), a.torch_seed)
                    turns += rows_t
                    runs += rows_r
                    for x in rows_t:
                        ft.write(json.dumps(x) + "\n")
                    for x in rows_r:
                        fr.write(json.dumps(x) + "\n")
                    print(f"A{asc} {mode} {start + len(part)}/{len(seeds)} seeds, {len(rows_r)} runs", flush=True)
    summarize(turns, runs, out)
    (out / "meta.json").write_text(json.dumps({"weights": str(a.weights), "step": step, "ascensions": ascensions,
                                               "modes": modes, "seeds": a.seeds, "seed_base": a.seed_base},
                                              indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
