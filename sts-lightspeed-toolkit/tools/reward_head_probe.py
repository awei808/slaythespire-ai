"""What decides a card pick: the deck-attention score on the offered cards vs the trunk logit on skip / leave.

    python tools/reward_head_probe.py --weights runs/silent_a20_next_3080ti/weights.pt --ascension 20 --seeds 100 \
        --out runs/reward_probe_a20

At every card-reward and shop screen this logs, per row: the three/five offered cards' logits (which in this model come
only from DeckAttention -- ``_dist`` zeroes the trunk's own logit on card slots), the best non-card choice's logit (the
SKIP row at a reward, relics / potions / removal / leave at a shop, all from the trunk), and which action was taken.
Writes ``probe.jsonl`` and prints per-screen aggregates.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "examples" / "silent_a20"))
sys.path.insert(0, str(ROOT / "bindings"))

from agent import EmbedAgent, block, no_unpick, token_keep  # noqa: E402
from sts_rl import N_ACTIONS, RewardConfig, StsVecEnv, native  # noqa: E402
from sts_rl.obs import N  # noqa: E402
from sts_rl.seeds import run_seed  # noqa: E402

ACT_CHOICE = native.ACT_CHOOSE
G_SCREEN = 6
K = N.CHOICE_KINDS


def load_agent(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    agent = EmbedAgent(**ck["model"]).to(device)
    agent.load_state_dict(ck["agent"])
    agent.eval()
    return agent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--ascension", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--seed-base", type=int, default=777)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    device = torch.device(a.device)
    agent = load_agent(a.weights, device)
    seeds = [run_seed(a.seed_base, i) for i in range(a.seeds)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    eps = []
    for start in range(0, len(seeds), a.chunk):
        part = seeds[start:start + a.chunk]
        env = StsVecEnv(n=len(part), ascension=a.ascension, characters="silent", max_steps=a.max_steps,
                        reward=RewardConfig(), stats=None, archive=None)
        obs, info = env.reset_seeds(part)
        seen = set()
        while len(seen) < len(part):
            o = torch.as_tensor(np.asarray(obs), device=device)
            mask = torch.as_tensor(np.asarray(info["mask"]), dtype=torch.bool, device=device)
            keep = token_keep(obs)
            # exactly as eval.py: no no_grad around the policy call (the grad path is a different GEMM and can flip a
            # near-tie, which changes the run)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                dist, _ = agent.dist_value(o, no_unpick(o, mask), keep=keep)
                acts = dist.logits.argmax(-1).cpu().numpy()
                with torch.no_grad():
                    z = agent._z(o)
                    e = agent.pi_enc(o, z)
                    body = agent._body(agent.pi_body, agent.pi_enc, e, o, z, keep)
                    logits = agent.pi(body).float()
                    # the same zeroing _dist does: offered cards get no trunk logit of their own
                    card = block(o, "choices")[..., 0] == K.index("CARD")
                    logits = logits * torch.cat([card.new_ones(card.shape[0], ACT_CHOICE), ~card,
                                                 card.new_ones(card.shape[0], N_ACTIONS - ACT_CHOICE - card.shape[1])], 1)
                    attn = agent.attn(agent.pi_enc, o, body).float()
                    total = logits + attn
            ob = np.asarray(obs)
            off, crows, cw = native.OBS_LAYOUT["choices"]
            ch = ob[:, off:off + crows * cw].reshape(len(part), crows, cw)
            validm = np.asarray(info["mask"])[:, ACT_CHOICE:ACT_CHOICE + ch.shape[1]] > 0
            screen = ob[:, G_SCREEN].astype(int)
            for i in range(len(part)):
                if i in seen:      # the slot already finished its one seeded run; its next run is not this seed
                    continue
                sc = int(screen[i])
                if sc not in (N.SCREEN_NAMES.index("REWARDS"), N.SCREEN_NAMES.index("SHOP")):
                    continue
                kinds = ch[i, :, 0].astype(int)
                valid = validm[i]
                cards = [j for j in range(ch.shape[1]) if valid[j] and kinds[j] == K.index("CARD")]
                noncard = [j for j in range(ch.shape[1]) if valid[j] and kinds[j] != K.index("CARD")]
                if not cards:
                    continue
                cs = [float(total[i, ACT_CHOICE + j]) for j in cards]
                ns = [(int(kinds[j]), str(ch[i, j, 1]), float(total[i, ACT_CHOICE + j])) for j in noncard]
                chosen = int(acts[i])
                row = {"screen": N.SCREEN_NAMES[sc], "seed": int(part[i]), "floor": int(ob[i, 3]),
                       "act": int(ob[i, 4]), "cards": cs,
                       "noncard": ns, "names": [str(ch[i, j, 1]) for j in cards],
                       "gold": int(ob[i, 2]),
                       "chosen_kind": (N.CHOICE_KINDS[int(kinds[chosen - ACT_CHOICE])]
                                       if ACT_CHOICE <= chosen < ACT_CHOICE + ch.shape[1] else "other"),
                       "chosen_idx": chosen - ACT_CHOICE}
                rows.append(row)
            obs, _, _, _, info = env.step(acts)
            for ep in info["episodes"]:
                s = int(ep["slot"])
                if s not in seen:
                    seen.add(s)
                    eps.append({"seed": int(ep["seed"]), "floor": int(ep["floor"]),
                                "deck": len(ep.get("deck", ())),
                                "picked": sum(1 for o in ep.get("card_offers", ()) if o.get("picked") is not None)})
    with open(out / "probe.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(out / "runs.jsonl", "w", encoding="utf-8") as f:
        for e in eps:
            f.write(json.dumps(e) + "\n")
    for name in ("REWARDS", "SHOP"):
        rr = [r for r in rows if r["screen"] == name]
        if not rr:
            continue
        margins, cardmax, nonmax = [], [], []
        for r in rr:
            cm = max(r["cards"])
            nm = max((v for _, _, v in r["noncard"]), default=float("-inf"))
            cardmax.append(cm)
            nonmax.append(nm)
            margins.append(cm - nm)
        import statistics as st
        print(f"{name}: n={len(rr)}  card-top {st.mean(cardmax):.2f} +- {st.pstdev(cardmax):.2f}  "
              f"best-noncard {st.mean(nonmax):.2f} +- {st.pstdev(nonmax):.2f}  "
              f"margin(card-noncard) {st.mean(margins):+.2f}  P(margin>0) {sum(m > 0 for m in margins) / len(margins):.1%}")


if __name__ == "__main__":
    main()
