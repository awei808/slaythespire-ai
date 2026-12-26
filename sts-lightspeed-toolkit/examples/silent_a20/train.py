"""PPO for the Silent A20 Transformer agent, trained on tree rollouts.

    python examples/silent_a20/train.py --steps 100000000 --out runs/silent_a20_tree
    python examples/silent_a20/train.py --tree-k 1 --out runs/silent_a20_flat      # no forking: plain PPO
    python examples/silent_a20/train.py --resume --steps 200000000 --out runs/silent_a20_tree
    python examples/silent_a20/train.py --ascension 0 --out runs/silent_a0          # A0 curriculum
    python examples/silent_a20/train.py --ascension 20 --eval-ascensions 0,20 \
        --init runs/silent_a0/weights.pt --out runs/silent_a20                      # A20, warm-started from A0
    python examples/silent_a20/train.py --selftest                                  # the pieces
    python examples/silent_a20/train.py --smoke                                     # a short run on small sizes
    python examples/silent_a20/train.py --seed-file seeds.txt --out runs/seed_pool   # explicit training seeds

The model is agent.py and the hyperparameters are config.json ("training"); the command line adds the run settings and
the tree (tree.py: forks off a shared prefix, the sibling difference between the branches).

Written to --out: weights.pt for play.py ({"agent": state dict}), train_state.pt to resume (both every --save-every
steps and at the end), log.jsonl (one row per iteration, one per evaluation), milestones/ (weights every
--milestone-every steps) and the training runs' archive (episodes.jsonl, runs/: python -m sts_rl.report <out>).

To stop a run and keep its progress, create the file STOP in --out: it stops after the iteration in progress, saved.
Training runs may start with extra cards, a thinner deck or a fixed card bundle (start_share, thin_share,
start_bundles/start_bundle_share: training-only, not the real game). Evaluations are the real game, on fixed seeds
that training never uses.

Speed: --compact leaves out the empty token slots of each batch (a state fills about 20-60 of the 194; the output is the
same, verify/compact_check.py), and then --micro 2048 fits: about twice the steps per second of the default path.
"""
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCKED_FULL_CONFIG = HERE / "config_v21_full.json"
DEFAULT_COMBAT_AUX = ROOT.parent / "data" / "sts_human" / "final_2020_11_30" / "combat_aux_human_v21.npz"
sys.path.insert(0, str(HERE))
from sts_rl import RewardConfig, RunArchive, RunStats, StsVecEnv, native  # noqa: E402

from agent import ACT_CHOICE, EmbedAgent, no_unpick, token_keep  # noqa: E402
from combat_aux import load_combat_aux_data  # noqa: E402
from graphs import GraphedPolicy  # noqa: E402
from ooc import CardPrior, OOC, SoftBCPrior  # noqa: E402
from ppo import macro_update, selftest, update  # noqa: E402
from rollout import Rollout, autocast, collect, returns  # noqa: E402
from tree import Tree  # noqa: E402

EVAL_SEED = 777     # evaluations only; training seeds are run_seed(--seed + 1000 * restarts, i) and on
REAL = lambda e: ("start_cards" not in e and "start_thin" not in e  # noqa: E731  (a real game: the starter deck)
                  and int(e.get("modifier", 0)) == 0)
U64 = (1 << 64) - 1


def load_seed_file(name):
    """Read an explicit training seed pool: one integer per line (``#`` starts a comment) or a JSON list.

    Returns (seeds, sha256 of the raw file). Unknown text, non-integers and values outside the unsigned 64-bit seed
    range raise ValueError: a typo must not silently change the training distribution."""
    p = Path(name)
    raw = p.read_bytes()
    text = raw.decode("utf-8")
    if text.lstrip().startswith("["):
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError("a JSON seed file must be a list of integers")
        if not all(isinstance(x, int) and not isinstance(x, bool) for x in data):
            raise ValueError("a JSON seed file must hold integers only (no strings, floats or booleans)")
        seeds = [int(x) for x in data]
    else:
        seeds = []
        for n, line in enumerate(text.splitlines(), 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            try:
                seeds.append(int(line))
            except ValueError as e:
                raise ValueError(f"{p}:{n}: not an integer seed: {line!r}") from e
    bad = [s for s in seeds if not 0 <= s <= U64]
    if bad:
        raise ValueError(f"{p}: {len(bad)} seed(s) outside 0..2^64-1, first {bad[0]}")
    if not seeds:
        raise ValueError(f"{p}: no seeds")
    return seeds, hashlib.sha256(raw).hexdigest()


def resolve_start_bundles(spec):
    """Validate training.start_bundles (exact English names in native.CARD_NAMES) and return raw card-id lists."""
    if spec is None:
        spec = []
    if isinstance(spec, (str, bytes)) or not isinstance(spec, (list, tuple)):
        raise ValueError("training.start_bundles must be a list of non-empty card-name lists")
    names = list(native.CARD_NAMES)
    out = []
    for bi, bundle in enumerate(spec):
        if isinstance(bundle, (str, bytes)) or not isinstance(bundle, (list, tuple)):
            raise ValueError(f"training.start_bundles[{bi}] must be a non-empty list of card names")
        if not bundle:
            raise ValueError(f"training.start_bundles[{bi}] is empty")
        ids = []
        for card in bundle:
            if not isinstance(card, str):
                raise ValueError(f"training.start_bundles[{bi}]: card name must be a string, got {card!r}")
            try:
                ids.append(names.index(card))
            except ValueError:
                raise ValueError(f"training.start_bundles[{bi}]: unknown card {card!r} "
                                 "(exact names from native.CARD_NAMES)")
        out.append(ids)
    return out


def parse_start_bundle_share(value):
    """Validate training.start_bundle_share: a probability in 0..1."""
    if isinstance(value, bool):
        raise ValueError(f"training.start_bundle_share must be a number in 0..1, got {value!r}")
    try:
        share = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"training.start_bundle_share must be a number in 0..1, got {value!r}")
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"training.start_bundle_share must be in 0..1, got {value!r}")
    return share


def file_sha256(path):
    """SHA256 of a file, or None when the path is empty/missing (so old runs without a prior stay resumable)."""
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dir_sha256(path):
    """Content hash of a directory tree (relative file names + each file's SHA256), or None if missing."""
    if not path:
        return None
    p = Path(path)
    if not p.is_dir():
        return None
    h = hashlib.sha256()
    for f in sorted(x for x in p.rglob("*") if x.is_file()):
        h.update(str(f.relative_to(p)).encode("utf-8"))
        h.update(bytes.fromhex(file_sha256(f) or ""))
    return h.hexdigest()


def core_version():
    p = ROOT / "sim" / "CORE_VERSION"
    if not p.is_file():
        return None
    lines = [x.strip() for x in p.read_text(encoding="utf-8").splitlines() if x.strip() and not x.lstrip().startswith("#")]
    return lines[-1] if lines else None


def seed_resume_plan(seeds, n, state):
    """What ``--resume --seed-file`` starts the slots with: (reset seeds, pool, next fallback seeds or None, mode).

    A resume starts one new run per slot. While the explicit pool has at least n seeds left, those runs are the next n
    pool seeds and the saved fallback ``next_seeds`` are kept untouched for after the pool is empty ("pool"). With fewer
    than n pool seeds, the rest of the pool fills the first slots and the saved fallback seeds the others ("mixed").
    With no pool left, the saved fallback seeds start the slots ("fallback"). The pool is the remainder of the file's
    seeds after the initial n, exactly as a fresh run sets it."""
    ns = [int(x) for x in state.get("next_seeds", [])]
    if len(ns) != n:
        raise ValueError(f"the checkpoint has {len(ns)} per-slot next seeds but n_envs={n}; "
                         "changing n_envs across a resume is not supported")
    total = len(seeds) - n
    if int(state.get("pool_total", -1)) != total:
        raise ValueError(f"the checkpoint's pool has {state.get('pool_total')} seeds, the file gives {total} after "
                         "the first n_envs; the file or n_envs changed")
    cursor = int(state.get("pool_cursor", -1))
    if not 0 <= cursor <= total:
        raise ValueError(f"invalid saved pool cursor {cursor} (pool {total})")
    remaining = seeds[n + cursor:]
    if len(remaining) >= n:
        return list(remaining[:n]), list(remaining[n:]), ns, "pool"
    if remaining:
        return list(remaining) + ns[:n - len(remaining)], [], None, "mixed"
    return ns, [], None, "fallback"


@torch.no_grad()
def evaluate(agent, env, runs, sample, amp, device, compact=False, ooc=None, bc_prior=None, bc_beta=0.0):
    """``runs`` runs of the real game from fixed seeds. sample: play as in training; else take the likeliest action."""
    obs, info = env.reset(seed=EVAL_SEED)
    eps = []
    while len(eps) < runs:
        o = torch.as_tensor(np.asarray(obs), device=device)
        m = no_unpick(o, torch.as_tensor(np.asarray(info["mask"]), dtype=torch.bool, device=device))
        if ooc is not None:
            ooc.apply(o, m)
        with autocast(device, amp):
            dist, _ = agent.dist_value(o, m, keep=token_keep(obs) if compact else None)
        if bc_prior is not None and bc_beta:
            lp = bc_prior.log_prior(obs, np.asarray(info["mask"]))
            logits = torch.log_softmax(dist.logits.float() + bc_beta * lp, -1)
            dist = torch.distributions.Categorical(logits=logits)
        act = dist.sample() if sample else dist.logits.argmax(-1)
        obs, _, _, _, info = env.step(act.cpu().numpy())
        eps += info["episodes"]
    return eps[:runs]


def ep_scalars(eps):
    """What finished runs say. win: the act 3 boss beaten (with all three keys the run goes on to act 4)."""
    floor = np.array([e["floor"] for e in eps], np.float64)
    act = np.array([e["act"] for e in eps])
    won = np.array([e["won"] for e in eps], bool)
    offers = [o["picked"] is not None for e in eps for o in e["card_offers"]]
    per_offers = [len(e.get("card_offers", ())) for e in eps]
    per_picks = [sum(1 for o in e.get("card_offers", ()) if o["picked"] is not None) for e in eps]
    per_skip = [1.0 - p / o for o, p in zip(per_offers, per_picks) if o > 0]
    turns = [int(f.get("turns") or 0) for e in eps for f in e.get("path", ()) if f.get("fought")]
    long_fights = [sum(1 for f in e.get("path", ()) if f.get("fought") and int(f.get("turns") or 0) >= 30)
                   for e in eps]
    return {"floor": float(floor.mean()), "floor_sd": float(floor.std()), "floor_max": int(floor.max()),
            "act": float(act.mean()), "win": float((won | (act == 4)).mean()), "heart": float((won & (act == 4)).mean()),
            "return": float(np.mean([e["return"] for e in eps])), "length": float(np.mean([e["length"] for e in eps])),
            "truncated": float(np.mean([bool(e.get("truncated", False)) for e in eps])),
            "turns_mean": float(np.mean(turns)) if turns else 0.0,
            "turns_max": int(max(turns)) if turns else 0,
            "long_fights": float(np.mean(long_fights)) if long_fights else 0.0,
            "picked": float(np.sum(offers) / len(eps)), "skip": float(1 - np.mean(offers)) if offers else 0.0,
            "picked_mean": float(np.mean(per_picks)), "picked_min": int(min(per_picks)), "picked_max": int(max(per_picks)),
            "skip_mean": float(np.mean(per_skip)) if per_skip else 0.0,
            "skip_min": float(min(per_skip)) if per_skip else 0.0,
            "skip_max": float(max(per_skip)) if per_skip else 0.0,
            "upgrades": float(np.mean([len(e.get("upgrades", [])) for e in eps])),
            "removed": float(np.mean([len(e.get("cards_removed", [])) for e in eps])),
            "deck": float(np.mean([len(e.get("deck", [])) for e in eps]))}


def save(out, agent, opt, step, resets, cfg, tr, asc, milestone=False, opt_w=None, modifier=None, seed_state=None,
         seed_file=None):
    sd = agent.state_dict()
    torch.save({"agent": sd, "steps": step, "model": cfg["model"], "training": tr, "ascension": asc,
                "modifier": modifier}, out / "weights.pt")
    state = {"agent": sd, "opt": opt.state_dict(), "step": step, "resets": resets, "ascension": asc,
             "opt_w": opt_w.state_dict() if opt_w is not None else None, "modifier": modifier}
    if seed_state is not None:      # old runs keep exactly the old checkpoint layout
        state["seed_state"] = seed_state
        state["seed_file"] = seed_file
    torch.save(state, out / "train_state.pt")
    if milestone:
        (out / "milestones").mkdir(exist_ok=True)
        shutil.copyfile(out / "weights.pt", out / "milestones" / f"w{step // 1_000_000:04d}M.pt")


def keep_awake():
    """While this process runs, the system does not go to sleep for idleness (a training run is not activity, and on
    mains power Windows sleeps after two idle hours by default). Windows only; it ends with the process and changes
    no setting."""
    if sys.platform == "win32":
        import ctypes
        ok = ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        print("idle sleep off while this runs" if ok else "could not ask the system to stay awake", flush=True)


def load_select(path):
    """Select-screen states + the teacher's first card slot (DISCARD, RETAIN and card rewards) for the select head /
    policy BC."""
    d = Path(path)
    z = np.load(d / "select_states.npz")
    obs, mask = z["obs"], z["mask"]
    keep, labels = [], []
    for i, line in enumerate(open(d / "labels.jsonl", encoding="utf-8")):
        r = json.loads(line)
        best = r.get("best") or []
        if r.get("task") in ("discard", "retain", "card") and len(best) == 1:
            keep.append(i)
            labels.append(int(best[0]))
    if not keep:
        return None
    return obs[keep], mask[keep], labels


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/silent_a20_tree")
    ap.add_argument("--config", default=None,
                    help="locked training config (default examples/silent_a20/config_v21_full.json); "
                         "pass '' for the legacy config.json; use another path only for explicit A/B variants")
    ap.add_argument("--ascension", type=int, default=None,
                    help="override config.json's ascension (0-20). --resume without it keeps the run's saved ascension")
    ap.add_argument("--eval-ascensions", default=None,
                    help="comma-separated ascensions to evaluate (default: the training one), e.g. 0,20")
    ap.add_argument("--steps", type=int, default=100_000_000, help="env steps to train to (--resume: from where it stopped)")
    ap.add_argument("--tree-k", type=int, default=4, help="slots per group; 1 = no forking (plain PPO)")
    ap.add_argument("--tree-every", type=int, default=16, help="steps between a group's forks, everywhere unless the "
                    "per-kind flags below say otherwise")
    for kind in ("ooc", "normal", "elite", "boss"):
        ap.add_argument("--every-" + kind, type=int, default=None,
                        help="steps between forks while the survivor is " + {"ooc": "out of combat", "normal": "in a normal fight",
                                                                            "elite": "in an elite fight", "boss": "in a boss fight"}[kind])
    ap.add_argument("--start-gap", type=int, default=0, help="a fight the group has not forked in yet forks at its first "
                    "state with a choice, no sooner than this many steps after its last fork (0 = off)")
    ap.add_argument("--sib-prior", type=float, default=1.0, help="weight of the critic's value among the sibling returns")
    ap.add_argument("--no-start-share", action="store_true", help="every training run starts with the real starter deck")
    ap.add_argument("--start-bundle-share", type=float, default=None,
                    help="override training.start_bundle_share (training-only fixed start bundles; 0 = real starter deck)")
    ap.add_argument("--modifier", action="store_true", default=None,
                    help="training-only enemy easing: each run gets modifier 1 (all enemy attack/HP/block/heal/summon "
                         "stats x9/10) with probability 40%% early, annealed to 20%% at 100M. Evaluation is always vanilla. "
                         "Default: config's 'modifier' (false)")
    ap.add_argument("--no-modifier", action="store_true",
                    help="turn the training-only enemy easing off even if the config or a resumed run has it on")
    ap.add_argument("--micro", type=int, default=1024, help="samples per forward and backward in the update")
    ap.add_argument("--compact", action="store_true", help="leave out the empty token slots of each batch (the same "
                    "output for less work: a state fills about 20 of the 75), alike states in one micro-batch")
    ap.add_argument("--no-graphs", action="store_true", help="do not run the update from captured CUDA graphs: each "
                    "operator is dispatched from Python, which is about a quarter slower")
    ap.add_argument("--token-budget", type=int, default=98_304,
                    help="with --compact: the most samples x tokens one forward and backward holds. A late run's states "
                         "carry three times the tokens of an early one's: they then go fewer to a micro-batch (about 4 GB)")
    ap.add_argument("--mem-cap", type=float, default=0.75,
                    help="the share of the GPU's memory this process may take; the rest stays with the display and other "
                         "programs. Past it PyTorch raises, and a micro-batch is halved, instead of the driver quietly "
                         "lending system memory (several times slower)")
    ap.add_argument("--eval-every", type=int, default=2_000_000)
    ap.add_argument("--eval-runs", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=1_000_000, help="steps between saves of weights.pt and train_state.pt")
    ap.add_argument("--milestone-every", type=int, default=10_000_000, help="steps between weights kept for good in milestones/")
    ap.add_argument("--log-every", type=int, default=5, help="iterations between console lines")
    ap.add_argument("--max-hours", type=float, default=0.0, help="stop and save after this long (0 = no limit)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed-file", default=None,
                    help="explicit training seed pool: a text file with one unsigned 64-bit seed per line (or a JSON "
                         "list). The first n_envs seeds start the slots; the rest are a FIFO pool for automatic resets. "
                         "Without it, the old run_seed(--seed + 1000*resets, i) schedule is unchanged. --resume with a "
                         "seed file restores the saved pool cursor and per-slot next seeds (same file and n_envs needed)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--allow-sleep", action="store_true", help="do not keep the system awake while training")
    ap.add_argument("--resume", action="store_true", help="continue the run in --out")
    ap.add_argument("--init", default=None, help="initialise the weights from another run's weights.pt (fresh "
                    "optimizer and step count; for the A0 -> A20 switch in a new --out)")
    ap.add_argument("--smoke", action="store_true", help="a short run on small sizes, with the state-sharing check on")
    ap.add_argument("--selftest", action="store_true", help="check the pieces and exit")
    ap.add_argument("--ooc", action="store_true", help="out-of-combat rules: force SMITH at healthy campfires and "
                    "keep only the human BC top card(s) on a card reward")
    ap.add_argument("--ooc-hp", type=float, default=0.5, help="campfire: mask REST when hp/max_hp >= this and SMITH is valid")
    ap.add_argument("--ooc-top", type=int, default=1, choices=(1, 2, 3), help="card reward: keep this many BC top cards")
    ap.add_argument("--ooc-bc", default=str(HERE.parents[1] / "runs" / "human_bc_final" / "card.pt"),
                    help="human BC card checkpoint used by --ooc")
    ap.add_argument("--ooc-no-cards", action="store_true", help="--ooc: campfire rule only, no BC card prior")
    ap.add_argument("--bc-prior", type=float, default=0.0,
                    help="soft human-BC prior weight on out-of-combat choices (card rewards, campfires): beta * log "
                         "p_human is added to the policy logits. 0 = off; a small value (0.05-0.2) is a prior, not a mask")
    ap.add_argument("--bc-card", default=str(HERE.parents[1] / "runs" / "human_bc_final" / "card.pt"),
                    help="human BC card checkpoint for --bc-prior")
    ap.add_argument("--bc-campfire", default=str(HERE.parents[1] / "runs" / "human_bc_final" / "campfire.pt"),
                    help="human BC campfire checkpoint for --bc-prior")
    ap.add_argument("--bc-campfire-scale", type=float, default=1.0,
                    help="multiplier on the campfire part of the --bc-prior log-prior (separate campfire upgrade target)")
    ap.add_argument("--w-every", type=int, default=0,
                    help="iterations between auxiliary macro-W updates (0 = off). W predicts the final floor from "
                         "out-of-combat states of runs that ended in the rollout")
    ap.add_argument("--w-lr", type=float, default=1e-3, help="learning rate of the macro-W readout")
    ap.add_argument("--w-epochs", type=int, default=1, help="passes over the labelled OOC samples per W update")
    ap.add_argument("--w-batch", type=int, default=512, help="samples per macro-W forward/backward")
    ap.add_argument("--select-data", default=None,
                    help="directory with select_states.npz + labels.jsonl for the auxiliary select head")
    ap.add_argument("--select-every", type=int, default=2, help="iterations between auxiliary select updates")
    ap.add_argument("--select-batch", type=int, default=64)
    ap.add_argument("--select-lr", type=float, default=3e-4)
    ap.add_argument("--select-bc", type=float, default=0.0,
                    help="weight of a policy cross-entropy on the select states (scripted RETAIN/DISCARD/card labels); "
                         "0 = only the auxiliary select head is trained")
    ap.add_argument("--select-bc-attn-only", action="store_true",
                    help="policy BC updates only the DeckAttention choice scorer, freezing the shared encoder/trunk "
                         "and other policy heads so out-of-combat and combat behaviour cannot drift")
    ap.add_argument("--select-repeats", type=int, default=1,
                    help="select-data SGD updates per select-every iteration (1 = legacy single update)")
    ap.add_argument("--combat-aux-data", default=str(DEFAULT_COMBAT_AUX),
                    help="NPZ of human-fight pre-states/targets from tools/build_combat_aux_data.py; '' disables")
    ap.add_argument("--aux-dmg-weight", type=float, default=None,
                    help="override training.aux_dmg_weight (incoming attack fraction auxiliary MSE)")
    ap.add_argument("--aux-hp-weight", type=float, default=None,
                    help="override training.aux_hp_weight (post-fight HP fraction auxiliary MSE)")
    ap.add_argument("--aux-batch", type=int, default=None,
                    help="override training.aux_batch (human aux states sampled per PPO micro-batch)")
    for key, kind in (("n-envs", int), ("rollout", int), ("epochs", int), ("minibatch", int), ("lr", float), ("gamma", float),
                      ("lam", float), ("clip", float), ("ent", float), ("vf", float)):
        ap.add_argument("--" + key, type=kind, default=None, help="overrides config.json")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    if not a.allow_sleep:
        keep_awake()

    torch.manual_seed(a.seed)
    torch.distributions.Distribution.set_default_validate_args(False)
    device = torch.device(a.device)
    amp = not a.no_amp
    ooc_rules = None
    if a.ooc:
        prior = None if a.ooc_no_cards else CardPrior(a.ooc_bc, device, top=a.ooc_top)
        ooc_rules = OOC(hp_threshold=a.ooc_hp, card_prior=prior)
        print(f"out-of-combat rules: campfire SMITH at HP >= {a.ooc_hp:.0%}, "
              f"card BC {'off' if prior is None else 'top' + str(a.ooc_top)}"
              + ("" if prior is None else f" ({a.ooc_bc})"), flush=True)
    bc_prior = None
    if a.bc_prior > 0:
        card = a.bc_card if Path(a.bc_card).exists() else None
        fire = a.bc_campfire if Path(a.bc_campfire).exists() else None
        if card is None and fire is None:
            ap.error("--bc-prior needs at least one of --bc-card / --bc-campfire")
        bc_prior = SoftBCPrior(card, fire, device, campfire_scale=a.bc_campfire_scale)
        print(f"human OOC soft prior: beta {a.bc_prior:g}, campfire scale {a.bc_campfire_scale:g}, "
              f"card {card}, campfire {fire}", flush=True)
    if device.type == "cuda" and 0 < a.mem_cap < 1:
        try:
            torch.cuda.set_per_process_memory_fraction(a.mem_cap, torch.cuda.current_device())
        except (AttributeError, RuntimeError) as e:   # a build without it (some ROCm builds): run without the cap
            print(f"no per-process memory cap on this build ({e}); continuing without it", flush=True)
    if a.config is None:
        cfg_path = LOCKED_FULL_CONFIG if LOCKED_FULL_CONFIG.is_file() else HERE / "config.json"
    elif a.config == "":
        cfg_path = HERE / "config.json"
    else:
        cfg_path = Path(a.config)
    if not cfg_path.is_file():
        ap.error(f"--config: no such file: {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_meta = {"path": str(cfg_path.resolve()), "sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest()}
    tr = dict(cfg["training"])
    for key in ("n_envs", "rollout", "epochs", "minibatch", "lr", "gamma", "lam", "clip", "ent", "vf"):
        if getattr(a, key) is not None:
            tr[key] = getattr(a, key)
    for key, val in (("aux_dmg_weight", a.aux_dmg_weight), ("aux_hp_weight", a.aux_hp_weight),
                     ("aux_batch", a.aux_batch)):
        if val is not None:
            tr[key] = val
    if a.start_bundle_share is not None:
        tr["start_bundle_share"] = a.start_bundle_share
    micro, eval_runs, log_every = a.micro, a.eval_runs, a.log_every
    if a.smoke:
        tr.update(n_envs=256, rollout=8, minibatch=512)
        micro, eval_runs, log_every = min(micro, 128), 40, 1
        a.steps = min(a.steps, 256 * 8 * 12)
    if a.no_start_share:
        tr.update(start_share=0.0, start_max=0, thin_share=0.0)
        if "start_bundle_share" in tr or "start_bundles" in tr:
            tr["start_bundle_share"] = 0.0
    raw_start_bundles = tr.get("start_bundles", [])
    if raw_start_bundles is None:
        raw_start_bundles = []
    try:
        start_bundles = resolve_start_bundles(raw_start_bundles)
        start_bundle_share = parse_start_bundle_share(tr.get("start_bundle_share", 0.0))
    except ValueError as e:
        ap.error(str(e))
    if start_bundle_share > 0.0 and not start_bundles:
        ap.error("training.start_bundle_share > 0 needs non-empty training.start_bundles")
    # A resumed run is locked to the model/training/reward config it was started with. Refuse silent config drift
    # (e.g. edited r_human_hp_by_floor or reward keys) instead of mixing old logp/reward definitions.
    saved_tcfg = None
    if a.resume and (Path(a.out) / "train_config.json").is_file():
        saved_tcfg = json.loads((Path(a.out) / "train_config.json").read_text(encoding="utf-8"))
        changed = [k for k in sorted(set(saved_tcfg.get("model", {})) | set(cfg["model"]))
                   if saved_tcfg.get("model", {}).get(k) != cfg["model"].get(k)]
        changed += [k for k in sorted(set(saved_tcfg.get("training", {})) | set(tr))
                    if saved_tcfg.get("training", {}).get(k) != tr.get(k)]
        if saved_tcfg.get("config", {}).get("sha256") not in (None, cfg_meta["sha256"]):
            changed.append("config.sha256")
        if changed:
            ap.error("--resume: config drift vs " + str(Path(a.out) / "train_config.json")
                     + f" in {changed}; use the original --config or start a new --out")
    # --resume keeps the easing it was trained with unless the CLI/config says otherwise. Read it before modifier_on;
    # the agent/optimizer checkpoint is loaded further down.
    resumed_modifier = None
    if a.resume and (Path(a.out) / "train_state.pt").is_file():
        resumed_modifier = torch.load(Path(a.out) / "train_state.pt", map_location="cpu",
                                      weights_only=True).get("modifier")
    if a.no_modifier:
        modifier_on = False
    elif a.modifier is not None:
        modifier_on = a.modifier
    elif "modifier" in tr:
        modifier_on = bool(tr["modifier"])
    elif resumed_modifier is not None:
        modifier_on = bool(resumed_modifier)     # --resume without --modifier keeps the run's easing
    else:
        modifier_on = False
    def modifier_share(at_step: int) -> float:
        """40% of runs eased up to 30M, linear to 20% at 100M, then constant. Evaluations pass 0."""
        if not modifier_on:
            return 0.0
        if at_step <= 30_000_000:
            return 0.40
        if at_step >= 100_000_000:
            return 0.20
        return 0.40 + (0.20 - 0.40) * (at_step - 30_000_000) / 70_000_000
    every = [x or a.tree_every for x in (a.every_ooc, a.every_normal, a.every_elite, a.every_boss)]   # ooc, normal, elite, boss
    n, T = tr["n_envs"], tr["rollout"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.jsonl", "a", buffering=1)

    def log(row):
        logf.write(json.dumps(row) + "\n")

    aux_dmg_w = float(tr.get("aux_dmg_weight", 0.0) or 0.0)
    aux_hp_w = float(tr.get("aux_hp_weight", 0.0) or 0.0)
    aux_active = bool(aux_dmg_w > 0 or aux_hp_w > 0)
    aux_path = str(a.combat_aux_data or "").strip()
    aux_data = None
    if aux_active:
        if not cfg["model"].get("combat_heads"):
            ap.error("aux_dmg_weight/aux_hp_weight need config model.combat_heads=true")
        if aux_hp_w > 0 and (not aux_path or not Path(aux_path).is_file()):
            ap.error(f"--combat-aux-data is required for aux_hp_weight: {aux_path!r}; "
                     "run tools/build_combat_aux_data.py first")
        if aux_path and Path(aux_path).is_file():
            aux_data = load_combat_aux_data(aux_path)
            print(f"combat aux data: {aux_data['obs'].shape[0]} human-fight states from {aux_path}", flush=True)
    agent = EmbedAgent(**cfg["model"]).to(device)
    opt = torch.optim.Adam(agent.parameters(), lr=tr["lr"], eps=1e-5)
    opt_w = torch.optim.Adam(agent.w.parameters(), lr=a.w_lr, eps=1e-5) if a.w_every > 0 else None
    sel = load_select(a.select_data) if a.select_data else None
    if sel is not None and agent.select is None:
        ap.error("--select-data needs a config with model.select_head=true")
    sel_opt = torch.optim.Adam(agent.select.parameters(), lr=a.select_lr, eps=1e-5) if sel is not None else None
    if sel is not None and a.select_bc > 0 and a.select_bc_attn_only and agent.attn is None:
        ap.error("--select-bc-attn-only needs a model with choice_set/DeckAttention")
    bc_params = (agent.attn.parameters() if (a.select_bc_attn_only and agent.attn is not None)
                 else agent.parameters())
    bc_opt = (torch.optim.Adam(bc_params, lr=a.select_lr, eps=1e-5)
              if (sel is not None and a.select_bc > 0) else None)
    if a.select_bc_attn_only:
        print("policy BC updates DeckAttention only (shared trunk/heads frozen)", flush=True)
    graphs = (GraphedPolicy(agent, amp) if (a.compact and not a.no_graphs and device.type == "cuda"
                                            and not aux_active) else None)
    if aux_active and a.compact and not a.no_graphs and device.type == "cuda":
        print("combat aux heads use the eager update path (CUDA graphs disabled)", flush=True)
    step, resets = 0, 0
    resumed_seed_state, resumed_seed_file = None, None
    asc = None if a.ascension is None else int(a.ascension)
    if a.resume and (out / "train_state.pt").is_file():
        ck = torch.load(out / "train_state.pt", map_location=device, weights_only=True)
        agent.load_state_dict(ck["agent"])
        opt.load_state_dict(ck["opt"])
        if opt_w is not None and ck.get("opt_w") is not None:
            opt_w.load_state_dict(ck["opt_w"])
        resumed_modifier = ck.get("modifier")
        resumed_seed_state, resumed_seed_file = ck.get("seed_state"), ck.get("seed_file")
        step, resets = ck["step"], ck.get("resets", 0) + 1
        if asc is None and "ascension" in ck:     # resume keeps the run's ascension unless --ascension says otherwise
            asc = int(ck["ascension"])
        print(f"resumed at {step:,} steps", flush=True)
    elif a.init:
        ck = torch.load(Path(a.init), map_location=device, weights_only=True)
        res = agent.load_state_dict(ck["agent"], strict=False)
        bad_missing = [k for k in res.missing_keys
                       if not (k.startswith("dmg.") or k.startswith("post_hp."))]
        if res.unexpected_keys or bad_missing:
            raise SystemExit(f"--init {a.init}: unexpected keys {res.unexpected_keys[:5]}, "
                             f"missing non-aux keys {bad_missing[:5]}")
        if res.missing_keys:
            print(f"initialised from {a.init} at step 0 (new combat heads initialised: "
                  f"{', '.join(res.missing_keys)})", flush=True)
        else:
            print(f"initialised from {a.init} at step 0", flush=True)
    if asc is None:
        asc = int(cfg["ascension"])
    if not 0 <= asc <= 20:
        ap.error("--ascension must be 0 to 20")
    eval_ascs = [asc] if not a.eval_ascensions else [int(x) for x in a.eval_ascensions.split(",") if x.strip()]
    if not eval_ascs or not all(0 <= x <= 20 for x in eval_ascs):
        ap.error("--eval-ascensions must be 0 to 20")
    eval_ascs = list(dict.fromkeys(eval_ascs))
    # An explicit seed pool: the first n seeds start the slots, the rest are drawn FIFO by automatic resets. The pool
    # cursor and each slot's next fallback seed are saved in train_state.pt, so --resume continues the same pool.
    seed_file = Path(a.seed_file).resolve() if a.seed_file else None
    seed_file_seeds, seed_file_meta = None, None
    if seed_file is not None:
        if not seed_file.is_file():
            ap.error(f"--seed-file: no such file: {seed_file}")
        try:
            seed_file_seeds, digest = load_seed_file(seed_file)
        except (OSError, ValueError) as e:
            ap.error(f"--seed-file: {e}")
        if len(seed_file_seeds) < n:
            ap.error(f"--seed-file: {len(seed_file_seeds)} seeds, but n_envs={n}; need at least n seeds")
        seed_file_meta = {"path": str(seed_file), "count": len(seed_file_seeds), "sha256": digest}
        if a.resume and resumed_seed_state is not None:
            saved = resumed_seed_file or {}
            if saved.get("sha256") != digest:
                ap.error(f"--seed-file: {seed_file} does not match the file this run was resumed from "
                         f"(sha256 {digest} vs saved {saved.get('sha256')}); refusing to mix seed pools")
        elif a.resume and (out / "train_state.pt").is_file():
            ap.error("--resume with --seed-file: the checkpoint has no saved seed-pool state (it was not trained with "
                     "a seed file); use --init for a new --out instead of resuming it with one")
    elif a.resume and resumed_seed_state is not None:
        ap.error("this run was trained with --seed-file; pass the same --seed-file to resume (resuming without it "
                 "would silently switch to the run_seed(--seed + 1000*resets, i) schedule)")
    # Formal runs of the locked full config must use an explicit seed pool: the legacy run_seed(--seed + ...)
    # schedule cannot be tied to the v2.1 train/held-out split.  --smoke and --config '' stay as test/legacy paths.
    if (cfg_path.name.startswith("config_v21") and not a.smoke and not a.resume
            and seed_file is None):
        ap.error("formal training with config_v21_full.json requires --seed-file (the locked fullrun train pool "
                 "or a cycled/locked file); use --smoke or --config '' only for non-formal tests")
    card_extra = cfg["model"].get("card_extra")
    fingerprint = {
        "config_sha256": cfg_meta["sha256"],
        "core_version": core_version(),
        "ascension": asc,
        "eval_ascensions": eval_ascs,
        "seed": a.seed,
        "seed_file_sha256": (seed_file_meta or {}).get("sha256"),
        "tree_k": a.tree_k,
        "tree_every": a.tree_every,
        "every_ooc": a.every_ooc,
        "every_normal": a.every_normal,
        "every_elite": a.every_elite,
        "every_boss": a.every_boss,
        "start_gap": a.start_gap,
        "sib_prior": a.sib_prior,
        "no_start_share": bool(a.no_start_share),
        "start_bundles": [list(b) for b in raw_start_bundles],
        "start_bundle_ids": start_bundles,
        "start_bundle_share": start_bundle_share,
        "bc_prior": a.bc_prior,
        "bc_campfire_scale": a.bc_campfire_scale,
        "bc_card_sha256": file_sha256(a.bc_card) if a.bc_prior > 0 else None,
        "bc_campfire_sha256": file_sha256(a.bc_campfire) if a.bc_prior > 0 else None,
        "ooc": bool(a.ooc),
        "ooc_hp": a.ooc_hp if a.ooc else None,
        "ooc_top": a.ooc_top if a.ooc else None,
        "ooc_no_cards": bool(a.ooc_no_cards) if a.ooc else None,
        "ooc_bc_sha256": file_sha256(a.ooc_bc) if (a.ooc and not a.ooc_no_cards) else None,
        "w_every": a.w_every,
        "w_lr": a.w_lr,
        "w_epochs": a.w_epochs,
        "w_batch": a.w_batch,
        "select_data_set": bool(a.select_data),
        "select_data_sha256": dir_sha256(a.select_data) if a.select_data else None,
        "select_every": a.select_every,
        "select_batch": a.select_batch,
        "select_lr": a.select_lr,
        "select_bc": a.select_bc,
        "select_bc_attn_only": bool(a.select_bc_attn_only),
        "select_repeats": a.select_repeats,
        "card_extra_sha256": file_sha256(HERE / card_extra) if card_extra else None,
        "aux_dmg_weight": aux_dmg_w,
        "aux_hp_weight": aux_hp_w,
        "aux_batch": int(tr.get("aux_batch", 256) or 256),
        "aux_data_sha256": file_sha256(aux_path) if aux_data is not None else None,
    }
    if saved_tcfg is not None:
        saved_fp = saved_tcfg.get("fingerprint")
        if saved_fp is None:     # pre-fingerprint train_config.json: compare the fields it recorded
            sargs = saved_tcfg.get("args", {}) or {}
            saved_fp = {}
            if saved_tcfg.get("config", {}).get("sha256") is not None:
                saved_fp["config_sha256"] = saved_tcfg["config"]["sha256"]
            if saved_tcfg.get("ascension") is not None:
                saved_fp["ascension"] = saved_tcfg["ascension"]
            if saved_tcfg.get("eval_ascensions") is not None:
                saved_fp["eval_ascensions"] = saved_tcfg["eval_ascensions"]
            if (saved_tcfg.get("seed_file") or {}).get("sha256") is not None:
                saved_fp["seed_file_sha256"] = saved_tcfg["seed_file"]["sha256"]
            for k in ("seed", "tree_k", "tree_every", "every_ooc", "every_normal", "every_elite", "every_boss",
                      "start_gap", "sib_prior", "bc_prior", "w_every", "w_lr", "w_epochs", "w_batch",
                      "select_every", "select_batch", "select_lr", "select_bc", "select_repeats"):
                if k in sargs:
                    saved_fp[k] = sargs[k]
            if "no_start_share" in sargs:
                saved_fp["no_start_share"] = bool(sargs["no_start_share"])
            if "ooc" in sargs:
                saved_fp["ooc"] = bool(sargs["ooc"])
                if saved_fp["ooc"]:
                    for k in ("ooc_hp", "ooc_top"):
                        if k in sargs:
                            saved_fp[k] = sargs[k]
                    if "ooc_no_cards" in sargs:
                        saved_fp["ooc_no_cards"] = bool(sargs["ooc_no_cards"])
            if "select_bc_attn_only" in sargs:
                saved_fp["select_bc_attn_only"] = bool(sargs["select_bc_attn_only"])
            if "select_data" in sargs:
                saved_fp["select_data_set"] = bool(sargs["select_data"])
        mismatched = [k for k, v in fingerprint.items() if k in saved_fp and saved_fp[k] != v]
        if mismatched:
            ap.error("--resume: fingerprint drift vs " + str(Path(a.out) / "train_config.json")
                     + f" in {mismatched}; start a new --out instead of mixing inputs")
    tcfg = {"args": vars(a), "config": cfg_meta, "training": tr, "model": cfg["model"], "ascension": asc,
            "eval_ascensions": eval_ascs, "fingerprint": fingerprint}
    if seed_file_meta is not None:
        tcfg["seed_file"] = seed_file_meta
    (out / "train_config.json").write_text(json.dumps(tcfg, indent=1))

    def rew(x):     # a scalar, or four per-act weights (r_hp_by_act / r_floor_by_act)
        return tuple(float(v) for v in x) if isinstance(x, (list, tuple)) else float(x)
    reward = RewardConfig(**{k[2:]: rew(x) for k, x in tr.items() if k.startswith("r_")})
    kw = dict(ascension=asc, characters=cfg["character"], max_steps=cfg["max_steps"], reward=reward)
    archive_meta = {"model": f"silent_a{asc}", "ascension": asc, "seed": a.seed, "tree_k": a.tree_k,
                    "tree_every": every, "start_gap": a.start_gap, "step": step}
    if seed_file_meta is not None:
        archive_meta["seed_file"] = seed_file_meta
    archive = RunArchive(out, keep_top=20, keep_floor=20, sample_rate=0.004, meta=archive_meta)
    env = StsVecEnv(n=n, archive=archive, copy=False, start_share=tr["start_share"], start_max=tr["start_max"],
                    thin_share=tr["thin_share"], modifier_share=modifier_share(step),
                    start_bundles=start_bundles, start_bundle_share=start_bundle_share, **kw)
    eval_envs = [(ea, StsVecEnv(n=100, **{**kw, "ascension": ea})) for ea in eval_ascs]   # always vanilla (no bundles)
    tree, ro, stats = Tree(n, a.tree_k, every, a.seed, a.start_gap), Rollout(T, n, device), RunStats()
    pool_total = len(seed_file_seeds) - n if seed_file_seeds is not None else 0

    def seed_state_now():
        """The seed schedule's exact resume point: the per-slot fallback seeds and how far the pool is drawn."""
        if seed_file_seeds is None:
            return None
        return {"next_seeds": env.next_seeds(),
                "pool_cursor": pool_total - env.seed_pool_size(), "pool_total": pool_total}

    if seed_file_seeds is not None and a.resume and resumed_seed_state is not None:
        try:
            reset_seeds, pool, next_seeds, mode = seed_resume_plan(seed_file_seeds, n, resumed_seed_state)
        except ValueError as e:
            ap.error(f"--resume with --seed-file: {e}")
        env.reset_seeds(reset_seeds)
        env.set_seed_pool(pool)
        if next_seeds is not None:      # pool still has seeds: keep the saved fallback untouched (do not shift it)
            env.set_next_seeds(next_seeds)
        cursor = int(resumed_seed_state["pool_cursor"])
        if mode == "pool":
            print(f"seed file: resumed at pool cursor {cursor}/{pool_total}, started the slots from the next {n} pool "
                  f"seeds ({len(pool)} left)", flush=True)
        elif mode == "mixed":
            print(f"seed file: resumed at pool cursor {cursor}/{pool_total}; fewer than {n} pool seeds left, so the "
                  "remaining pool seeds start some slots and the saved fallback seeds (outside the file) the rest",
                  flush=True)
        else:
            print(f"seed file: resumed at pool cursor {cursor}/{pool_total} (pool exhausted); the slots start from "
                  "the saved fallback seeds (outside the file)", flush=True)
    elif seed_file_seeds is not None:
        env.reset_seeds(seed_file_seeds[:n])
        env.set_seed_pool(seed_file_seeds[n:])
        print(f"seed file: {len(seed_file_seeds)} seeds from {seed_file} (sha256 {digest[:12]}), the first {n} reset "
              f"the slots, {pool_total} in the auto-reset pool", flush=True)
    else:
        env.reset(seed=a.seed + 1000 * resets)     # each start its own runs; the evaluation seeds are never trained on
    print(f"{n} envs x {T} steps, A{asc}, eval {','.join('A' + str(x) for x in eval_ascs)}, tree k={a.tree_k} "
          f"every {every} (out of combat, normal, elite, boss), start gap "
          f"{a.start_gap}, minibatch {tr['minibatch']} x {micro}{', compact tokens' if a.compact else ''}"
          f"{', cuda graphs' if graphs else ''}, "
          f"{sum(p.numel() for p in agent.parameters()) / 1e6:.2f}M parameters, {device}", flush=True)

    next_eval, next_save, it, t_start = step + a.eval_every, step + a.save_every, 0, time.perf_counter()
    next_milestone = (step // a.milestone_every + 1) * a.milestone_every
    try:
        while step < a.steps:
            agent.eval()
            used_share = modifier_share(step)       # the share this rollout starts new runs with
            if modifier_on:
                env.set_modifier_share(used_share)
            t0 = time.perf_counter()
            v_last, forks, eps, shared, by = collect(env, tree, agent, ro, amp, device, check=a.smoke,
                                                     compact=a.compact, ooc=ooc_rules,
                                                     bc_prior=bc_prior, bc_beta=a.bc_prior)
            adv, vt, cmp = returns(ro, v_last, a.tree_k, tr["gamma"], tr["lam"], a.sib_prior)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            agent.train()
            oom_retries = 0
            while True:      # a micro-batch that does not fit is halved (the few optimizer steps taken are repeated)
                try:
                    m = update(agent, opt, ro, adv, vt, tr, micro, amp, device, compact=a.compact, budget=a.token_budget,
                               graphs=graphs, bc_prior=bc_prior, bc_beta=a.bc_prior, prior=ro.prior,
                               aux_data=aux_data, aux_batch=int(tr.get("aux_batch", 256) or 256))
                    break
                except torch.cuda.OutOfMemoryError:
                    opt.zero_grad(set_to_none=True)
                    oom_retries += 1
                    if graphs is not None:
                        # The graph pools are not part of the allocator cache: dropping the object is what frees
                        # them. Retry eagerly first; only halve micro if eager also does not fit.
                        graphs.graphs.clear()
                        graphs.eager.clear()
                        graphs = None
                        print(f"OOM: dropped CUDA graphs (micro {micro}), retrying eagerly", flush=True)
                    else:
                        new_micro = max(micro // 2, 64)
                        if new_micro == micro:
                            raise
                        print(f"OOM: micro {micro} -> {new_micro}", flush=True)
                        micro = new_micro
                    torch.cuda.empty_cache()
                    if oom_retries > 6:
                        raise
            if device.type == "cuda":
                torch.cuda.synchronize()
            for t in range(T):                       # the normaliser moves between rollouts, never inside one
                agent.norm.update(torch.as_tensor(ro.obs[t], device=device))
            step, it = step + T * n, it + 1
            sel_loss = None
            bc_loss = None
            if sel is not None and it % a.select_every == 0:
                for _repeat in range(max(1, a.select_repeats)):
                    n_sel = min(a.select_batch, len(sel[2]))
                    idx = np.random.randint(0, len(sel[2]), n_sel)
                    o_s = torch.as_tensor(sel[0][idx], device=device)
                    m_s = torch.as_tensor(sel[1][idx], dtype=torch.bool, device=device)
                    y_s = torch.as_tensor([sel[2][j] for j in idx], device=device)
                    scores = agent.select_scores(o_s, m_s)
                    sel_loss = torch.nn.functional.cross_entropy(scores, y_s)
                    sel_opt.zero_grad(set_to_none=True)
                    sel_loss.backward()
                    sel_opt.step()
                    if bc_opt is not None:
                        dist_s, _ = agent.dist_value(o_s, m_s, keep=token_keep(o_s) if a.compact else None)
                        bc_loss = torch.nn.functional.cross_entropy(dist_s.logits, ACT_CHOICE + y_s)
                        bc_opt.zero_grad(set_to_none=True)
                        (a.select_bc * bc_loss).backward()
                        bc_opt.step()
                        if a.select_bc_attn_only:
                            agent.zero_grad(set_to_none=True)   # drop the unused grads on frozen params
            w_mae = None
            if opt_w is not None and it % a.w_every == 0:
                w_mae = macro_update(agent, opt_w, ro, device, compact=a.compact,
                                     epochs=a.w_epochs, batch=a.w_batch)
            real = [e for e in eps if REAL(e)]
            for e in real:
                stats.add(e)
            # Training-only start bundles (e.g. share 1.0) put start_cards on every run, so `real` can be empty.
            # Keep the log's train_* scalars informative from the available complete runs, without counting
            # constructed runs in RunStats/archive/real evaluation (those stay real-only).
            stat_eps = real
            if not stat_eps and eps:
                stat_eps = [e for e in eps if not e.get("truncated", False)] or eps
            row = {"step": step, "it": it, "asc": asc, "sps": T * n / (time.perf_counter() - t0), "rollout_s": t1 - t0,
                   "update_s": time.perf_counter() - t1, "forks_per_tick": forks / T, "shared": shared,
                   "cohort": (ro.coh >= 0).float().mean().item(), "micro": micro,
                   "tokens": m[5], "micro_min": int(m[6]),       # what the micro-batches held (a late run's grow heavy)
                   "graphs": graphs.captures if graphs else 0,
                   "modifier_share": used_share,
                   "pg": m[0], "vl": m[1], "ent": m[2], "kl": m[3], "clipfrac": m[4]}
            if seed_file_seeds is not None:
                row["seed_pool_left"] = env.seed_pool_size()   # a seed-file run: how much of the explicit pool remains
            if sel_loss is not None:
                row["select_loss"] = float(sel_loss)
            if bc_loss is not None:
                row["select_bc_loss"] = float(bc_loss)
            if len(m) >= 9 and (aux_dmg_w or aux_hp_w):
                row["aux_dmg_mse"] = float(m[8])
                row["aux_hp_mse"] = float(m[9])
            if opt_w is not None:
                row["w_n"] = int(ro.w_mask.sum())
                if w_mae is not None:
                    row["w_mae"] = w_mae
            if cmp[0]:
                row.update(mse_v=(cmp[1] / cmp[0]).item(), mse_b=(cmp[2] / cmp[0]).item())   # fork states: critic, siblings
            if a.tree_k > 1:                    # forks per fight, by kind (the plan's own measure of the density)
                per_fight = np.where(by[1] > 0, by[0] / np.maximum(by[1], 1), 0.0).tolist()
                row.update(forks_by=by[0].tolist(), fights_by=by[1].tolist(), forks_per_fight=per_fight)
            row.update({"train_" + k: v for k, v in ep_scalars(stat_eps).items()} if stat_eps else {})
            if device.type == "cuda":
                row["peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
            log(row)
            if it % log_every == 0:
                print(f"{step / 1e6:8.1f}M  {row['sps']:>6,.0f}/s  rollout {row['rollout_s']:5.1f}s  update "
                      f"{row['update_s']:6.1f}s  floor {row.get('train_floor', 0):4.1f}  win {row.get('train_win', 0):5.1%}  "
                      f"len {row.get('train_length', 0):5.0f}  skip {row.get('train_skip_mean', 0):.0%}  ent {m[2]:.2f}  kl {m[3]:.4f}  clip {m[4]:4.1%}  vl {m[1]:.3f}"
                      f"  forks {forks / T:5.1f}/tick  cohort {row['cohort']:5.1%}  shared {shared:5.1%}"
                      f"  {m[5]:.0f} tok/sample  micro >= {int(m[6])}  peak {row.get('peak_gb', 0):.2f} GB"
                      + (f"  forks/fight normal {row['forks_per_fight'][1]:.1f} elite {row['forks_per_fight'][2]:.1f} "
                         f"boss {row['forks_per_fight'][3]:.1f}" if "forks_per_fight" in row else "")
                      + (f"  mse_v {row['mse_v']:.3f}  mse_b {row['mse_b']:.3f}" if "mse_v" in row else "")
                      + (f"  seeds left {row['seed_pool_left']:,}" if "seed_pool_left" in row else ""), flush=True)

            if step >= next_eval:
                agent.eval()
                for ea, eval_env in eval_envs:
                    for mode, sample in (("sampled", True), ("greedy", False)):
                        e = ep_scalars(evaluate(agent, eval_env, eval_runs, sample, amp, device,
                                                compact=a.compact, ooc=ooc_rules,
                                                bc_prior=bc_prior, bc_beta=a.bc_prior))
                        log({"step": step, "eval": mode, "asc": ea, **e})
                        print(f"{step / 1e6:8.1f}M  A{ea} eval {mode:8s} floor {e['floor']:5.2f} +-{e['floor_sd']:4.1f} "
                              f"(max {e['floor_max']:2d})  win {e['win']:5.1%}  heart {e['heart']:5.1%}  act {e['act']:.2f}"
                              f"  return {e['return']:.2f}  len {e['length']:.0f}  picked {e['picked_mean']:.1f}/run [{e['picked_min']}-{e['picked_max']}]"
                              f"  skip {e['skip_mean']:.0%} [{e['skip_min']:.0%}-{e['skip_max']:.0%}]  upg {e['upgrades']:.1f}  deck {e['deck']:.1f}"
                              f"  trunc {e['truncated']:.1%}  turns {e['turns_mean']:.1f}/{e['turns_max']}"
                              f"  long {e['long_fights']:.2f}", flush=True)
                next_eval += a.eval_every
            if step >= next_save:
                milestone = step >= next_milestone
                save(out, agent, opt, step, resets, cfg, tr, asc, milestone=milestone,
                     opt_w=opt_w, modifier=modifier_on, seed_state=seed_state_now(), seed_file=seed_file_meta)
                stats.save(out / "stats.json")
                next_save += a.save_every
                while next_milestone <= step:
                    next_milestone += a.milestone_every
            if (out / "STOP").is_file():     # how to stop a run between two iterations with everything saved: a background
                (out / "STOP").unlink()      # process on Windows does not get Ctrl+C, so it is asked by file
                print("STOP found: stopping with everything saved", flush=True)
                break
            if a.max_hours and time.perf_counter() - t_start > a.max_hours * 3600:
                print("time limit reached", flush=True)
                break
    except BaseException:
        save(out, agent, opt, step, resets, cfg, tr, asc, opt_w=opt_w, modifier=modifier_on,
             seed_state=seed_state_now(), seed_file=seed_file_meta)
        raise
    save(out, agent, opt, step, resets, cfg, tr, asc, milestone=True, opt_w=opt_w, modifier=modifier_on,
         seed_state=seed_state_now(), seed_file=seed_file_meta)
    stats.save(out / "stats.json")
    archive.close()
    print(f"trained {step:,} steps; evaluation (greedy) of the final policy:", flush=True)
    for ea, eval_env in eval_envs:
        print(f"A{ea}: " + RunStats(evaluate(agent, eval_env, eval_runs, False, amp, device,
                                             compact=a.compact, ooc=ooc_rules,
                                             bc_prior=bc_prior, bc_beta=a.bc_prior)).summary(), flush=True)


if __name__ == "__main__":
    main()
