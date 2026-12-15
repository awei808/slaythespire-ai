"""Paired per-seed evaluation of one checkpoint or a probability-average ensemble.

    python examples/silent_a20/eval.py --weights runs/silent_a20_3m_hp40/milestones/w0003M.pt \
        --name 3M --ascensions 20 --modes greedy --seeds 1000 --out runs/eval_3m_1k

The seed table is fixed by ``--seed-base`` and ``--seeds``: seed i is ``run_seed(seed_base, i)``.  A 200-run
monitoring evaluation is the first 200 entries of the same table, so it is a strict subset of a 1,000-run decision
evaluation (the chunk size only changes batching).  Each slot runs exactly one seeded run; episodes a slot starts after
an early finish are ignored.

``--weights a,b,c`` averages the action probabilities (and values) of the checkpoints: each agent keeps its own
``RunningNorm``.  The primary mode is greedy; sampled is secondary and uses a fixed torch seed.

``--combat-weights`` is a hybrid: in battle (global block column 7) the action comes from these weights, everywhere
else from ``--weights``.  It measures whether a combat-specialised policy transfers when the out-of-combat policy is
kept at the baseline, without training a merged checkpoint.

Writes ``<out>/eval_seeds.jsonl`` (one row per model/asc/mode/seed) and ``<out>/meta.json``; pair two files with
``tools/paired_eval.py``.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "bindings"))

from agent import ACT_CHOICE, ACT_DISCARD, ACT_POTION, EmbedAgent, no_unpick, token_keep  # noqa: E402
from ooc import CHOICE_OFF, CHOICE_ROWS, CHOICE_W, G_OFF, G_SCREEN, K_CARD, SCREEN_REWARDS, CardPrior, OOC  # noqa: E402
from sts_rl import RewardConfig, StsVecEnv, native  # noqa: E402
from sts_rl.seeds import run_seed, seed_string  # noqa: E402


def _canon(name):
    s = str(name or "").lower()
    return "".join(ch for ch in s if ch.isalnum())


class ForceCards:
    """On a card-reward screen offering one of these cards, keep only those card actions (skip is masked too)."""

    def __init__(self, names):
        keys = {_canon(x) for x in names.split(",") if x.strip()}
        self.ids = torch.tensor([i + 1 for i, n in enumerate(native.CARD_NAMES) if _canon(n) in keys], dtype=torch.long)
        self.names = sorted(keys)

    def apply(self, o, m):
        if not len(self.ids):
            return
        screen = o[:, G_OFF + G_SCREEN].round().long()
        rows = (screen == SCREEN_REWARDS).nonzero(as_tuple=True)[0]
        if not len(rows):
            return
        c = o[rows, CHOICE_OFF:CHOICE_OFF + CHOICE_ROWS * CHOICE_W].view(-1, CHOICE_ROWS, CHOICE_W)
        hit = (c[..., 0] == K_CARD) & (c[..., 5] > 0) & torch.isin(c[..., 1].long(), self.ids.to(o.device))
        for pos in torch.nonzero(hit.any(1)).flatten().tolist():
            row = int(rows[pos])
            allowed = [ACT_CHOICE + int(j) for j in torch.nonzero(hit[pos]).flatten().tolist()]
            allowed = [a for a in allowed if bool(m[row, a])]
            if not allowed:
                continue
            m[row, :] = False
            m[row, allowed] = True


class EnsembleAgent:
    """Probability-average of several checkpoints; every agent keeps its own normalisation buffers."""

    def __init__(self, agents):
        self.agents = agents

    def eval(self):
        for a in self.agents:
            a.eval()
        return self

    @torch.no_grad()
    def dist_value(self, obs, mask, keep=None):
        probs, values = [], []
        for a in self.agents:
            d, v = a.dist_value(obs, mask, keep=keep)
            probs.append(d.probs.float())
            values.append(v.float())
        return torch.distributions.Categorical(probs=torch.stack(probs).mean(0)), torch.stack(values).mean(0)

    @torch.no_grad()
    def value(self, obs, keep=None):
        return torch.stack([a.value(obs, keep=keep).float() for a in self.agents]).mean(0)


def load_agent(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    agent = EmbedAgent(**ck["model"]).to(device)
    agent.load_state_dict(ck["agent"])
    agent.eval()
    return agent, int(ck.get("steps", ck.get("step", 0)))


@torch.no_grad()
def evaluate(agent, name, step, ascensions, modes, seeds, chunk, device, amp, compact, out_path, torch_seed,
             max_steps, combat_agent=None, combat_acts=None, combat_potions="combat", ooc=None, episodes_out=None,
             force_cards=None):
    f = open(out_path, "w", encoding="utf-8")
    epf = open(episodes_out, "w", encoding="utf-8") if episodes_out else None
    written = 0
    for asc in ascensions:
        for mode in modes:
            torch.manual_seed(torch_seed)
            for start in range(0, len(seeds), chunk):
                part = seeds[start:start + chunk]
                env = StsVecEnv(n=len(part), ascension=asc, characters="silent", max_steps=max_steps,
                                reward=RewardConfig(), stats=None, archive=None)
                obs, info = env.reset_seeds(part)
                seen = set()
                while len(seen) < len(part):
                    o = torch.as_tensor(np.asarray(obs), device=device)
                    m = no_unpick(o, torch.as_tensor(np.asarray(info["mask"]), dtype=torch.bool, device=device))
                    if ooc is not None:
                        ooc.apply(o, m)
                    if force_cards is not None:
                        force_cards.apply(o, m)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(amp and device.type == "cuda")):
                        keep = token_keep(obs) if compact else None
                        dist, _ = agent.dist_value(o, m, keep=keep)
                        if combat_agent is not None:
                            cdist, _ = combat_agent.dist_value(o, m, keep=keep)
                            battle = o[:, 7] > 0
                            if combat_acts is not None:
                                battle = battle & torch.isin(o[:, 4].long(),
                                                             torch.as_tensor(combat_acts, device=o.device))
                            logits = torch.where(battle.unsqueeze(-1), cdist.logits, dist.logits)
                            if combat_potions == "baseline":
                                keep = torch.ones(logits.shape[1], dtype=torch.bool, device=o.device)
                                keep[ACT_POTION:ACT_DISCARD] = False
                                logits = torch.where(keep, logits, dist.logits)
                            dist = torch.distributions.Categorical(logits=logits)
                    act = dist.logits.argmax(-1) if mode == "greedy" else dist.sample()
                    obs, _, _, _, info = env.step(act.cpu().numpy())
                    for ep in info["episodes"]:
                        slot = int(ep["slot"])
                        if slot in seen:
                            continue
                        seen.add(slot)
                        seed = int(ep["seed"])
                        if seed != part[slot]:
                            raise RuntimeError(f"slot {slot}: env seed {seed} != requested {part[slot]}")
                        if epf is not None:
                            epf.write(json.dumps({**ep, "eval_asc": asc, "eval_mode": mode},
                                                 ensure_ascii=False, default=str) + "\n")
                        path = ep.get("path") or []
                        fight_turns = [int(f.get("turns") or 0) for f in path if f.get("fought")]
                        picked = sum(1 for o in ep.get("card_offers", ()) if o.get("picked") is not None)
                        offers = len(ep.get("card_offers", ()))
                        row = {"step": int(step), "asc": int(asc), "mode": mode, "model": name,
                               "seed": seed, "seed_string": seed_string(seed),
                               "floor": int(ep["floor"]), "won": bool(ep["won"]), "act": int(ep["act"]),
                               "return": float(ep.get("return", 0.0)),
                               "length": int(ep.get("length", ep.get("steps", 0))),
                               "truncated": bool(ep.get("truncated", False)),
                               "turns_total": int(sum(fight_turns)),
                               "turns_max": int(max(fight_turns) if fight_turns else 0),
                               "fights": len(fight_turns),
                               "upgrades": len(ep.get("upgrades", ())),
                               "deck": len(ep.get("deck", ())),
                               "relics": len(ep.get("relics", ())),
                               "picked": picked, "offers": offers,
                               "skip": (1.0 - picked / offers) if offers else None,
                               "prismatic": any("Prismatic" in str(r) for r in ep.get("relics", ())),
                               "death": ep.get("death")}
                        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                        written += 1
                print(f"{name} A{asc} {mode:8s} {start + len(part):5d}/{len(seeds)} seeds", flush=True)
    f.close()
    if epf is not None:
        epf.close()
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="one weights.pt, or comma-separated for a probability ensemble")
    ap.add_argument("--combat-weights", default=None,
                    help="hybrid routing: these weights decide in battle, --weights decides out of combat; "
                         "one weights.pt or comma-separated for an ensemble")
    ap.add_argument("--combat-acts", default=None,
                    help="restrict --combat-weights to battles in these acts, e.g. 1 or 1,2 (default: all acts)")
    ap.add_argument("--combat-potions", choices=("combat", "baseline"), default="combat",
                    help="hybrid: which weights choose in-battle potion actions (default: the combat weights)")
    ap.add_argument("--ooc-hp", type=float, default=None,
                    help="out-of-combat rule: at a campfire with hp/max_hp >= this and SMITH available, mask REST")
    ap.add_argument("--ooc-bc", default=str(ROOT / "runs" / "human_bc_final" / "card.pt"),
                    help="human BC card checkpoint used by --ooc-hp unless --ooc-no-cards")
    ap.add_argument("--ooc-top", type=int, default=1, choices=(1, 2, 3),
                    help="--ooc-hp: keep this many BC top cards on a card-reward screen")
    ap.add_argument("--ooc-no-cards", action="store_true", help="--ooc-hp: campfire rule only, no card prior")
    ap.add_argument("--force-cards", default=None,
                    help="comma-separated card names; on a reward screen offering one, keep only those card actions")
    ap.add_argument("--name", default=None, help="model name in the JSONL; default: file stem or ensembleK")
    ap.add_argument("--ascensions", default="20", help="comma-separated, e.g. 20 or 0,20")
    ap.add_argument("--modes", default="greedy,sampled", help="comma-separated: greedy,sampled")
    ap.add_argument("--seeds", type=int, default=1000)
    ap.add_argument("--seed-base", type=int, default=777)
    ap.add_argument("--seed-file", default=None,
                    help="explicit seed list (one unsigned 64-bit integer per line, # comments, or a JSON list); "
                         "overrides --seed-base/--seeds. Use this to evaluate the B/D full-run seed sets.")
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--out", default="runs/eval")
    ap.add_argument("--episodes-out", default=None,
                    help="also write every finished episode dict (card offers, path, ...) as JSONL")
    ap.add_argument("--step", type=int, default=None, help="step recorded in the rows (default: checkpoint step)")
    ap.add_argument("--torch-seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-compact", action="store_true")
    a = ap.parse_args()

    paths = [Path(x.strip()) for x in a.weights.split(",") if x.strip()]
    if not paths:
        ap.error("--weights is empty")
    for p in paths:
        if not p.is_file():
            ap.error(f"missing weights: {p}")
    device = torch.device(a.device)
    agents, steps = [], []
    for p in paths:
        ag, st = load_agent(p, device)
        agents.append(ag)
        steps.append(st)
    agent = agents[0] if len(agents) == 1 else EnsembleAgent(agents)
    agent.eval()
    combat_agent = None
    combat_paths = [Path(x.strip()) for x in (a.combat_weights or "").split(",") if x.strip()]
    if combat_paths:
        for p in combat_paths:
            if not p.is_file():
                ap.error(f"missing combat weights: {p}")
        cagents = [load_agent(p, device)[0] for p in combat_paths]
        combat_agent = cagents[0] if len(cagents) == 1 else EnsembleAgent(cagents)
        combat_agent.eval()
    combat_acts = None
    if a.combat_acts:
        combat_acts = sorted({int(x) for x in a.combat_acts.split(",") if x.strip()})
        if not combat_acts or any(x < 1 or x > 4 for x in combat_acts):
            ap.error("--combat-acts must be a comma-separated subset of 1,2,3,4")
    ooc_rules = None
    if a.ooc_hp is not None:
        if not 0.0 <= a.ooc_hp <= 1.0:
            ap.error("--ooc-hp must be in [0, 1]")
        prior = None
        if not a.ooc_no_cards:
            if not Path(a.ooc_bc).is_file():
                ap.error(f"missing --ooc-bc checkpoint: {a.ooc_bc}")
            prior = CardPrior(a.ooc_bc, device, top=a.ooc_top)
        ooc_rules = OOC(hp_threshold=a.ooc_hp, card_prior=prior)
    force_cards = ForceCards(a.force_cards) if a.force_cards else None
    step = a.step if a.step is not None else max(steps)
    name = a.name or (f"ensemble{len(agents)}" if len(agents) > 1 else paths[0].stem)
    if combat_agent is not None and a.name is None:
        name += "+combat"
    ascensions = [int(x) for x in a.ascensions.split(",") if x.strip()]
    modes = [x.strip() for x in a.modes.split(",") if x.strip()]
    if not modes or any(m not in ("greedy", "sampled") for m in modes):
        ap.error("--modes must be greedy and/or sampled")
    if a.chunk <= 0:
        ap.error("--chunk must be positive")
    seed_file = Path(a.seed_file).resolve() if a.seed_file else None
    if seed_file is not None:
        if not seed_file.is_file():
            ap.error(f"--seed-file: no such file: {seed_file}")
        raw = seed_file.read_bytes()
        text = raw.decode("utf-8")
        if text.lstrip().startswith("["):
            seeds = [int(x) for x in json.loads(text)]
        else:
            seeds = []
            for n, line in enumerate(text.splitlines(), 1):
                line = line.split("#", 1)[0].strip()
                if not line:
                    continue
                try:
                    seeds.append(int(line))
                except ValueError as e:
                    ap.error(f"--seed-file: {seed_file}:{n}: not an integer seed: {line!r}")
        bad = [s for s in seeds if not 0 <= s <= (1 << 64) - 1]
        if bad:
            ap.error(f"--seed-file: {len(bad)} seed(s) outside 0..2^64-1, first {bad[0]}")
        if not seeds:
            ap.error(f"--seed-file: no seeds: {seed_file}")
        seed_meta = {"path": str(seed_file), "count": len(seeds),
                     "sha256": hashlib.sha256(raw).hexdigest()}
    else:
        if a.seeds <= 0:
            ap.error("--seeds must be positive")
        seeds = [run_seed(a.seed_base, i) for i in range(a.seeds)]
        seed_meta = {"seed_base": a.seed_base, "count": len(seeds)}

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"weights": [str(p) for p in paths], "name": name, "step": step, "ascensions": ascensions,
            "combat_weights": [str(p) for p in combat_paths], "combat_acts": combat_acts,
            "combat_potions": a.combat_potions,
            "ooc_hp": a.ooc_hp, "ooc_cards": (None if a.ooc_hp is None else (not a.ooc_no_cards)),
            "ooc_top": a.ooc_top, "force_cards": (force_cards.names if force_cards else None),
            "modes": modes, "seeds": len(seeds), "seed_base": (None if seed_file is not None else a.seed_base), "chunk": a.chunk,
            "seed_file": seed_meta, "torch_seed": a.torch_seed, "max_steps": a.max_steps,
            "compact": not a.no_compact, "amp": not a.no_amp,
            "first_seed": seed_string(seeds[0]), "last_seed": seed_string(seeds[-1])}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    written = evaluate(agent, name, step, ascensions, modes, seeds, a.chunk, device, not a.no_amp,
                       not a.no_compact, out / "eval_seeds.jsonl", a.torch_seed, a.max_steps,
                       combat_agent=combat_agent, combat_acts=combat_acts, combat_potions=a.combat_potions,
                       ooc=ooc_rules, episodes_out=a.episodes_out, force_cards=force_cards)
    print(f"wrote {written} rows to {out / 'eval_seeds.jsonl'} ({name}, seeds {meta['first_seed']}..{meta['last_seed']})")


if __name__ == "__main__":
    main()
