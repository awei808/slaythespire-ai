"""Collect card-reward screens for the card teacher and label them with the human BC card model.

    python tools/collect_card_teacher.py --weights runs/v2_reward2_a20_20m/weights.pt \
        --seed-file /workspace/data/sts_human/fullrun_seeds_heldout.txt --seeds 2000 \
        --out runs/card_select_teacher

Output (same layout as the DISCARD/RETAIN select datasets):
    select_states.npz   obs [n, OBS_SIZE] float32, mask [n, N_ACTIONS] bool
    labels.jsonl        {"task": "card", "best": [slot], "probs": [...], "slots": [...], ...}

The label is the human BC ``runs/human_bc_final/card.pt`` top-1 over the 3 offered cards + skip.  ``probs`` is the
teacher distribution over ``slots`` (soft targets are kept for a later soft-CE/KL variant).  Screens with fewer or
more than three card choices, or cards missing from the human vocabulary, are skipped.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "bindings"))
sys.path.insert(0, str(ROOT / "examples" / "silent_a20"))

from agent import ACT_CHOICE, EmbedAgent, no_unpick, token_keep  # noqa: E402
from ooc import (CHOICE_OFF, CHOICE_ROWS, CHOICE_W, G_OFF, G_SCREEN, K_CARD, K_SKIP,
                 SCREEN_REWARDS, CardPrior)  # noqa: E402
from sts_rl import RewardConfig, StsVecEnv, native  # noqa: E402


def load_agent(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    agent = EmbedAgent(**ck["model"]).to(device)
    agent.load_state_dict(ck["agent"])
    agent.eval()
    return agent, int(ck.get("steps", ck.get("step", 0)))


def load_seeds(path, n):
    if path:
        seeds = []
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#"):
                seeds.append(int(line))
    else:
        seeds = list(range(n))
    if n:
        seeds = seeds[:n]
    return seeds


def card_names(o):
    ch = o[CHOICE_OFF:CHOICE_OFF + CHOICE_ROWS * CHOICE_W].reshape(CHOICE_ROWS, CHOICE_W)
    out = []
    for j in range(CHOICE_ROWS):
        if int(round(float(ch[j, 0]))) == K_CARD and float(ch[j, 5]) > 0:
            cid = int(round(float(ch[j, 1])))
            out.append(native.CARD_NAMES[cid - 1] if 0 < cid <= len(native.CARD_NAMES) else "?")
    return out


@torch.no_grad()
def collect_one(agent, seeds, device, amp, compact, n_envs, max_steps, max_screens):
    obs_all, mask_all, meta_all = [], [], []
    for start in range(0, len(seeds), n_envs):
        part = seeds[start:start + n_envs]
        env = StsVecEnv(n=len(part), ascension=20, characters="silent", max_steps=max_steps,
                        reward=RewardConfig(), stats=None, archive=None)
        obs, info = env.reset_seeds(part)
        done = np.zeros(len(part), bool)
        last_screen = np.full(len(part), -1, np.int64)
        while not done.all():
            o = torch.as_tensor(np.asarray(obs), device=device)
            m = no_unpick(o, torch.as_tensor(np.asarray(info["mask"]), dtype=torch.bool, device=device))
            screen = o[:, G_OFF + G_SCREEN].round().long().cpu().numpy()
            for i in range(len(part)):
                if done[i] or screen[i] != SCREEN_REWARDS or last_screen[i] == SCREEN_REWARDS:
                    continue
                names = card_names(o[i].cpu().numpy())
                if len(names) != 3:
                    continue
                obs_all.append(o[i].cpu().numpy().astype(np.float32))
                mask_all.append(m[i].cpu().numpy().astype(bool))
                meta_all.append({"seed": int(part[i]), "floor": float(o[i, G_OFF + 3].item()),
                                 "act": int(o[i, G_OFF + 4].item())})
                if max_screens and len(obs_all) >= max_screens:
                    done[:] = True
                    break
            last_screen = screen.copy()
            if done.all():
                break
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(amp and device.type == "cuda")):
                keep = token_keep(np.asarray(obs)) if compact else None
                dist, _ = agent.dist_value(o, m, keep=keep)
            act = dist.sample()
            obs, _, term, trunc, info = env.step(act.cpu().numpy())
            done |= np.asarray(term) | np.asarray(trunc)
        print(f"  {start + len(part):5d}/{len(seeds)} seeds, screens {len(obs_all)}", flush=True)
        if max_screens and len(obs_all) >= max_screens:
            break
    return obs_all, mask_all, meta_all


def label_screens(obs, mask, meta, card_bc, device):
    teacher = CardPrior(card_bc, device, top=1)
    logp = teacher.log_prior(obs, mask)
    keep, labels = [], []
    for i in range(len(obs)):
        ch = obs[i, CHOICE_OFF:CHOICE_OFF + CHOICE_ROWS * CHOICE_W].reshape(CHOICE_ROWS, CHOICE_W)
        slots, card_slots, skip_slots = [], [], []
        for j in range(CHOICE_ROWS):
            kind = int(round(float(ch[j, 0])))
            good = float(ch[j, 5]) > 0
            if good and kind in (K_CARD, K_SKIP) and bool(mask[i, ACT_CHOICE + j]):
                slots.append(j)
                if kind == K_CARD:
                    card_slots.append(j)
                else:
                    skip_slots.append(j)
        if len(slots) < 4:
            continue
        acts = [ACT_CHOICE + j for j in slots]
        z = logp[i, acts]
        if not np.isfinite(z).any() or (float(z.max()) == 0.0 and float(z.min()) == 0.0):
            continue
        z = z - z.max()
        p = np.exp(z)
        p /= p.sum()
        best = int(slots[int(np.argmax(z))])
        keep.append(i)
        labels.append({"task": "card", "best": [best], "slots": slots,
                       "card_slots": card_slots, "skip_slots": skip_slots,
                       "cards": card_names(obs[i]),
                       "probs": [float(x) for x in p], **meta[i]})
    return keep, labels


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="comma-separated checkpoints; screens from each are merged")
    ap.add_argument("--seed-file", default=None)
    ap.add_argument("--seeds", type=int, default=2000, help="number of seeds (from the file, or 0..n-1)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--card-bc", default=str(ROOT / "runs" / "human_bc_final" / "card.pt"))
    ap.add_argument("--n-envs", type=int, default=256)
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--max-screens", type=int, default=0, help="stop after this many screens (0 = no cap)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-compact", action="store_true")
    a = ap.parse_args()

    device = torch.device(a.device)
    seeds = load_seeds(a.seed_file, a.seeds)
    print(f"seeds {len(seeds)}", flush=True)
    obs_all, mask_all, meta_all = [], [], []
    for w in [x.strip() for x in a.weights.split(",") if x.strip()]:
        agent, step = load_agent(w, device)
        print(f"collect {w} (step {step:,})", flush=True)
        o, m, meta = collect_one(agent, seeds, device, not a.no_amp, not a.no_compact,
                                 a.n_envs, a.max_steps, a.max_screens - len(obs_all) if a.max_screens else 0)
        for z in meta:
            z["source"] = w
        obs_all += o
        mask_all += m
        meta_all += meta
        if a.max_screens and len(obs_all) >= a.max_screens:
            break
    if not obs_all:
        raise SystemExit("no card screens collected")
    obs = np.stack(obs_all)
    mask = np.stack(mask_all)
    keep, labels = label_screens(obs, mask, meta_all, a.card_bc, device)
    print(f"collected {len(obs)} screens, teacher-labelled {len(keep)}", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "select_states.npz", obs=obs[keep], mask=mask[keep])
    with open(out / "labels.jsonl", "w", encoding="utf-8") as f:
        for r in labels:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "meta.json").write_text(json.dumps({
        "weights": [x.strip() for x in a.weights.split(",") if x.strip()],
        "seeds": len(seeds), "screens": len(obs), "labelled": len(keep),
        "card_bc": a.card_bc, "source": "tools/collect_card_teacher.py",
    }, indent=1), encoding="utf-8")
    print(f"wrote {out}/select_states.npz ({len(keep)} x {obs.shape[1]}) and labels.jsonl", flush=True)


if __name__ == "__main__":
    main()
