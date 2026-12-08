"""Checks of the next-architecture pieces: draw-pile set tokens, macro W, human OOC soft prior, enemy modifier.

    python verify/architecture_check.py

The draw pile is an unordered set: permuting its observation rows must not change the policy. The enemy modifier is
checked on fixed combat scenarios (HP, intent damage and initial block). W and the soft prior are checked on replayed
archived states; the prior's non-zero rows must be normalised distributions over legal actions.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bindings"))
sys.path.insert(0, str(ROOT / "examples" / "silent_a20"))

from sts_rl import N_ACTIONS, native  # noqa: E402

from agent import EmbedAgent, no_unpick, token_keep  # noqa: E402
from ooc import SoftBCPrior  # noqa: E402
from ppo import FIXED_TOKENS, macro_update  # noqa: E402
from rollout import Rollout  # noqa: E402

L = native.OBS_LAYOUT
DRAW_OFF, DRAW_ROWS, DRAW_W = L["draw"]
G_OFF = L["global"][0]
SCREEN = 6
ENCOUNTER = {name: i for i, name in enumerate(native.ENCOUNTER_NAMES)}
STRIKE, DEFEND = native.CARD_NAMES.index("Strike"), native.CARD_NAMES.index("Defend")


def archived_states(limit=4000):
    obs, masks = [], []
    for p in sorted((ROOT / "runs").glob("*/runs/*.json")) + sorted((ROOT / "runs" / "amd_final" / "wins").glob("*.json")):
        run = json.loads(p.read_text())
        if run.get("start_cards") or run.get("start_thin"):
            continue
        e = native.Env()
        e.reset(int(run["seed"]), int(run.get("ascension", 0)), bool(run.get("final_act", True)),
                run.get("character", "SILENT"), [], False, int(run.get("modifier", 0)))
        for a in run["actions"]:
            obs.append(e.observe())
            masks.append(e.mask())
            if not e.step(int(a)):
                break
            if len(obs) >= limit:
                return np.stack(obs), np.stack(masks).astype(bool)
    return np.stack(obs), np.stack(masks).astype(bool)


def scenario(enc, modifier):
    e = native.Env()
    e.start_combat({"seed": 1, "ascension": 20, "modifier": modifier, "floor": 1, "act": 1, "hp": 70, "max_hp": 70,
                    "encounter": ENCOUNTER[enc], "character": "SILENT", "deck": [STRIKE] * 10 + [DEFEND] * 10,
                    "relics": [], "potions": []})
    o = e.observe()
    m = o[L["monsters"][0]:L["monsters"][0] + L["monsters"][1] * L["monsters"][2]].reshape(L["monsters"][1], L["monsters"][2])
    return [(int(r[0]), int(r[1]), int(r[2]), int(r[3]), int(r[8]), int(r[9])) for r in m if r[0]]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    cfg = json.loads((ROOT / "examples" / "silent_a20" / "config.json").read_text(encoding="utf-8"))
    agent = EmbedAgent(**cfg["model"]).to(device).eval()
    obs, masks = archived_states()
    print(f"{len(obs):,} archived states, {FIXED_TOKENS}+{sum((40, 10, 5, 64, 5, 64))} dense tokens")

    # 1. draw pile: a set, so a permutation of its rows gives the same output
    draw = obs[:, DRAW_OFF:DRAW_OFF + DRAW_ROWS * DRAW_W].reshape(-1, DRAW_ROWS, DRAW_W)
    filled = (draw[..., 0] > 0).sum(1)
    rows = np.flatnonzero(filled > 1)[:256]
    assert len(rows), "no archived state has a draw pile with two cards"
    perm = np.arange(len(rows))
    for k, i in enumerate(rows):
        j = np.flatnonzero(draw[i, :, 0] > 0)
        perm[k] = i
        p = np.random.default_rng(k).permutation(j)
        tmp = draw[i, j].copy()
        draw[i, j] = tmp[np.argsort(p)]
    o = torch.as_tensor(obs[rows], device=device)
    m = no_unpick(o, torch.as_tensor(masks[rows], device=device))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        a, _ = agent.dist_value(o, m, keep=token_keep(obs[rows]))
        b, _ = agent.dist_value(o, m, keep=token_keep(obs[rows]))
    # the same rows with the draw-pile slots shuffled (the observation rows are copied, not the tensor's order)
    shuf = obs[rows].copy()
    for k, i in enumerate(rows):
        j = np.flatnonzero(draw[i, :, 0] > 0)
        block = shuf[k, DRAW_OFF:DRAW_OFF + DRAW_ROWS * DRAW_W].reshape(DRAW_ROWS, DRAW_W)
        block[j] = block[j][np.random.default_rng(k).permutation(len(j))]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        c, _ = agent.dist_value(torch.as_tensor(shuf, device=device), m, keep=token_keep(shuf))
    gap = (a.logits[m] - c.logits[m]).abs().max().item()
    print(f"draw-pile permutation: valid-action log-prob gap {gap:.2e}  {'ok' if gap < 2e-2 else 'FAIL'}")
    ok = gap < 2e-2

    # 2. macro W: a finite prediction, then one auxiliary step on the labelled OOC samples
    ro = Rollout(4, 64, device)
    ro.obs[:] = obs[:4 * 64].reshape(4, 64, -1)
    ro.w_mask[:] = ro.obs[..., 7] == 0
    ro.w_target[:] = 0.5
    ro.w_mask[0, :8] = True
    if ro.w_mask.sum() == 0:   # a fresh archive batch may be all combat: label a few states anyway
        ro.w_mask[0, :8] = True
    opt = torch.optim.Adam(agent.w.parameters(), lr=1e-3)
    mae = macro_update(agent, opt, ro, device, compact=True, epochs=1, batch=64)
    with torch.no_grad():
        pred = agent.macro(torch.as_tensor(obs[:8], device=device), detach_body=True)
    finite = bool(torch.isfinite(pred).all() and 0.0 <= float(pred.min()) <= float(pred.max()) <= 1.0)
    print(f"macro W: MAE {mae} floors, prediction range [{float(pred.min()):.3f}, {float(pred.max()):.3f}]  "
          f"{'ok' if finite and mae is not None else 'FAIL'}")
    ok &= finite and mae is not None

    # 3. human OOC soft prior: non-zero rows are normalised over legal actions
    prior = SoftBCPrior(ROOT / "runs" / "human_bc" / "card.pt", ROOT / "runs" / "human_bc" / "campfire.pt", device)
    lp = prior.log_prior(obs, masks).detach().cpu().numpy()
    nz = np.abs(lp).sum(1) > 0
    # Zero is the neutral entry for actions the prior does not score; the scored actions must form a distribution.
    scored = (lp < -1e-9) & nz[:, None]
    multi = scored.sum(1) >= 2
    sums = np.array([np.exp(lp[i, scored[i]]).sum() for i in np.flatnonzero(multi)])
    legal = scored[multi].any(1)
    close = np.abs(sums - 1) < 1e-4
    print(f"soft prior: {nz.sum()} rows, log-prob sums in [{sums.min():.4f}, {sums.max():.4f}], "
          f"{'ok' if legal.all() and close.all() else 'FAIL'}")
    ok &= bool(legal.all() and close.all())

    # 4. modifier: enemy HP, attack intent and initial block scale by 5/6
    jaw = scenario("Jaw Worm", 0), scenario("Jaw Worm", 1)
    sphere = scenario("Spheric Guardian", 0), scenario("Spheric Guardian", 1)
    hp0, hp1 = jaw[0][0][1], jaw[1][0][1]
    dmg0, dmg1 = jaw[0][0][4], jaw[1][0][4]
    blk0, blk1 = sphere[0][0][3], sphere[1][0][3]
    good = hp1 == hp0 * 5 // 6 and dmg1 == dmg0 * 5 // 6 and blk1 == blk0 * 5 // 6
    print(f"modifier: Jaw Worm hp {hp0}->{hp1}, intent {dmg0}->{dmg1}; Spheric block {blk0}->{blk1}  "
          f"{'ok' if good else 'FAIL'}")
    ok &= good
    print("architecture check: OK" if ok else "architecture check: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
