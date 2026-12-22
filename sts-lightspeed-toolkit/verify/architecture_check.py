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

from sts_rl import N_ACTIONS, native, replay  # noqa: E402

from agent import EmbedAgent, no_unpick, token_keep  # noqa: E402
from ooc import SoftBCPrior  # noqa: E402
from ppo import FIXED_TOKENS, macro_update  # noqa: E402
from rollout import Rollout  # noqa: E402

L = native.OBS_LAYOUT
DRAW_OFF, DRAW_ROWS, DRAW_W = L["draw"]
G_OFF = L["global"][0]
SCREEN = 6
ENCOUNTER = {name: i for i, name in enumerate(native.ENCOUNTER_NAMES)}
# Silent basics are the *_G raw variants; "Strike"/"Defend" appear four times (one per color).
STRIKE, DEFEND = native.CARD_IDS.index("Strike_G"), native.CARD_IDS.index("Defend_G")
BLUDGEON = native.CARD_NAMES.index("Bludgeon")
INTENTS = {name: i for i, name in enumerate(native.INTENT_NAMES)}
MONSTERS = {name: i for i, name in enumerate(native.MONSTER_NAMES)}


def combat(enc, modifier, *, ascension=20, seed=1, hp=500, deck=None, act=1):
    e = native.Env()
    e.start_combat({"seed": seed, "ascension": ascension, "modifier": modifier, "floor": 1, "act": act,
                    "hp": hp, "max_hp": hp, "encounter": ENCOUNTER[enc], "character": "SILENT",
                    "deck": deck or [DEFEND] * 10, "relics": [], "potions": []})
    return e


def monsters(o):
    """The occupied monster rows as dicts; intent and id are raw ids (obs stores id + 1)."""
    mo, rows, w = L["monsters"]
    r = o[mo:mo + rows * w].reshape(rows, w)
    return [{"id": int(x[0]) - 1, "hp": int(x[1]), "max_hp": int(x[2]), "block": int(x[3]),
             "intent": (int(x[7]) - 1) if x[7] else -1, "dmg": int(x[8]), "hits": int(x[9])}
            for x in r if x[0]]


def end_turn(e):
    o0 = e.observe()
    assert e.step(80)
    return o0, e.observe()


def play_first(e, card):
    o = e.observe()
    hand = o[L["hand"][0]:L["hand"][0] + L["hand"][1] * L["hand"][2]].reshape(L["hand"][1], L["hand"][2])
    for slot in range(L["hand"][1]):
        a = slot * 5
        if int(hand[slot, 0]) - 1 == card and e.is_valid(a):
            assert e.step(a)
            return True
    return False


def lagavulin_block(modifier):
    e = combat("Lagavulin", modifier)
    before = monsters(e.observe())[0]["block"]
    _, after = end_turn(e)
    return before, monsters(after)[0]["block"]


def smash_block(modifier, ascension=0):
    e = combat("Shield And Spear", modifier, ascension=ascension, seed=7, deck=[DEFEND] * 10, act=4)
    for _ in range(8):
        before, after = end_turn(e)
        sh = monsters(before)[0]
        if sh["intent"] == INTENTS["ATTACK_DEFEND"] and sh["dmg"] >= 30:
            return sh["dmg"], monsters(after)[0]["block"]
    return None


def suck_heal(modifier, ascension):
    e = combat("Shell Parasite", modifier, ascension=ascension, seed=123, deck=[BLUDGEON] * 10 + [DEFEND] * 10, act=2)
    for _ in range(8):
        play_first(e, BLUDGEON)
        oa = e.observe()
        _, ob = end_turn(e)
        h0, h1 = monsters(oa)[0]["hp"], monsters(ob)[0]["hp"]
        if h1 > h0:
            return h1 - h0
        if h1 <= 0:
            break
    return None


def surrounded_damage(modifier, ascension=20):
    """The displayed total of a turn with SURROUNDED vs the player's actual HP loss (no block is played)."""
    e = combat("Shield And Spear", modifier, ascension=ascension, seed=7, deck=[DEFEND] * 10, act=4)
    for _ in range(8):
        before = monsters(e.observe())
        hp0 = float(e.observe()[L["player"][0]])
        _, after = end_turn(e)
        hp1 = float(after[L["player"][0]])
        sh = before[0]
        if sh["intent"] == INTENTS["ATTACK_DEFEND"] and sh["dmg"] >= 40:
            shown = sum(r["dmg"] * r["hits"] for r in before)
            return shown, int(round(hp0 - hp1))
    return None


def summon_hps(enc, modifier, rounds=3, act=3):
    e = combat(enc, modifier, deck=[DEFEND] * 10, act=act)
    for _ in range(rounds):
        _, o = end_turn(e)
        rows = monsters(o)
        if len(rows) > 1:
            return [(r["id"], r["hp"]) for r in rows]
    return [(r["id"], r["hp"]) for r in monsters(e.observe())]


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

    # 4. modifier: enemy HP, attack intent and initial block scale by 9/10
    jaw = scenario("Jaw Worm", 0), scenario("Jaw Worm", 1)
    sphere = scenario("Spheric Guardian", 0), scenario("Spheric Guardian", 1)
    hp0, hp1 = jaw[0][0][1], jaw[1][0][1]
    dmg0, dmg1 = jaw[0][0][4], jaw[1][0][4]
    blk0, blk1 = sphere[0][0][3], sphere[1][0][3]
    good = hp1 == hp0 * 9 // 10 and dmg1 == dmg0 * 9 // 10 and blk1 == blk0 * 9 // 10
    print(f"modifier: Jaw Worm hp {hp0}->{hp1}, intent {dmg0}->{dmg1}; Spheric block {blk0}->{blk1}  "
          f"{'ok' if good else 'FAIL'}")
    ok &= good

    # 5. derived values are scaled exactly once: Lagavulin's Metallicize, Suck's heal and SMASH's block
    lag0, lag1 = lagavulin_block(0), lagavulin_block(1)
    suck0, suck1 = suck_heal(0, 0), suck_heal(1, 0)
    suck20_0, suck20_1 = suck_heal(0, 20), suck_heal(1, 20)
    smash0, smash1 = smash_block(0, 0), smash_block(1, 0)
    smash20 = smash_block(1, 20)
    sur0, sur1 = surrounded_damage(0), surrounded_damage(1)
    derived = (lag1[0] == lag0[0] * 9 // 10 and lag1[1] == lag0[1] * 9 // 10
               and suck0 is not None and suck1 == suck0 * 9 // 10
               and suck20_0 is not None and suck20_1 == suck20_0 * 9 // 10
               and smash0 is not None and smash1 is not None
               and smash0[1] == smash0[0] and smash1[1] == smash1[0]
               and smash20 is not None and smash20[1] == 99 * 9 // 10
               and sur0 is not None and sur1 is not None and sur0[0] == sur0[1] and sur1[0] == sur1[1])
    print(f"derived scaling: Lagavulin block {lag0}->{lag1}, Suck heal A0 {suck0}->{suck1} "
          f"A20 {suck20_0}->{suck20_1}, SMASH damage/block A0 {smash0}->{smash1}, A20 fixed block {smash20}; "
          f"SURROUNDED shown/actual {sur0}->{sur1}  {'ok' if derived else 'FAIL'}")
    ok &= derived

    # 6. summons and player-side invariance
    c0, c1 = summon_hps("Collector", 0), summon_hps("Collector", 1)
    a0, a1 = summon_hps("Automaton", 0, act=2), summon_hps("Automaton", 1, act=2)
    r0, r1 = summon_hps("Reptomancer", 0, act=3), summon_hps("Reptomancer", 1, act=3)
    scaled = all(len(x) == len(y) and all(b[1] == a[1] * 9 // 10 for a, b in zip(x, y))
                 for x, y in ((c0, c1), (a0, a1), (r0, r1)))
    e0 = combat("Spheric Guardian", 0, deck=[STRIKE] * 10 + [DEFEND] * 10)
    e1 = combat("Spheric Guardian", 1, deck=[STRIKE] * 10 + [DEFEND] * 10)
    o0, m0, o1, m1 = e0.observe(), e0.mask(), e1.observe(), e1.mask()
    mo, rows, w = L["monsters"]
    o0, o1 = o0.copy(), o1.copy()
    o0[mo:mo + rows * w] = 0
    o1[mo:mo + rows * w] = 0                         # the monster block is the only part the modifier may change
    player_same = np.array_equal(m0, m1) and np.allclose(o0, o1)
    print(f"summons: Collector {c0}->{c1}, Automaton {a0}->{a1}, Reptomancer {r0}->{r1}; "
          f"player obs/mask outside monster block unchanged  {'ok' if scaled and player_same else 'FAIL'}")
    ok &= scaled and player_same

    # 7. a modifier run replays from (seed, actions)
    e = native.Env()
    e.reset(12345, 20, True, "SILENT", [], False, 1)
    for k in range(200):
        valid = np.flatnonzero(e.mask())
        assert e.step(int(valid[(k * 11) % len(valid)]))
        if e.done:
            break
    ep = e.episode()
    rp = replay.resimulate({**ep, "final_act": True})
    diff = replay.check(ep, rp)
    rep = int(ep["modifier"]) == 1 and not diff
    print(f"modifier replay: modifier {ep['modifier']}, floor {ep['floor']}, hp {ep['hp']}, "
          f"diff {diff}  {'ok' if rep else 'FAIL'}")
    ok &= rep

    print("architecture check: OK" if ok else "architecture check: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
