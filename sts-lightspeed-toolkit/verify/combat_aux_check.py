"""Checks of the combat auxiliary heads: observation-derived damage target, post-fight HP data path,
and the EmbedAgent aux readouts sharing the policy trunk without changing the policy/value output.

    python verify/combat_aux_check.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bindings"))
sys.path.insert(0, str(ROOT / "examples" / "silent_a20"))

from agent import EmbedAgent, no_unpick  # noqa: E402
from combat_aux import incoming_damage_target, load_combat_aux_data, sample_aux_batch  # noqa: E402
from sts_rl import N_ACTIONS, OBS_SIZE, native  # noqa: E402

L = native.OBS_LAYOUT
G_HP, G_MAX_HP, G_IN_BATTLE = 0, 1, 7
PL_OFF = L["player"][0]
MO_OFF, MO_ROWS, MO_W = L["monsters"]


def obs_in_battle(block=0, max_hp=70, monsters=()):
    o = np.zeros((1, OBS_SIZE), np.float32)
    o[0, G_HP] = max_hp
    o[0, G_MAX_HP] = max_hp
    o[0, G_IN_BATTLE] = 1
    o[0, PL_OFF + 2] = block
    for row, (dmg, hits, dead) in enumerate(monsters):
        q = o[0, MO_OFF + row * MO_W: MO_OFF + (row + 1) * MO_W]
        q[0] = np.float32(native.MONSTER_NAMES.index("JAW_WORM") + 1)
        q[1], q[2] = 20.0, 20.0
        q[4] = 1.0 if dead else 0.0
        q[8], q[9] = float(dmg), float(hits)
    return o


def target_checks():
    # two live attackers 10x2 and 0x0 (non-attack), one dead attacker ignored, block 5 -> (20 - 5) / 70
    o = obs_in_battle(block=5, monsters=[(10, 2, False), (0, 0, False), (99, 1, True)])
    got = float(incoming_damage_target(o)[0])
    assert abs(got - 15.0 / 70.0) < 1e-6, got
    # block covers all incoming -> zero; no battle flag -> zero
    assert float(incoming_damage_target(obs_in_battle(block=100, monsters=[(10, 2, False)]))[0]) == 0.0
    o2 = o.copy(); o2[0, G_IN_BATTLE] = 0
    assert float(incoming_damage_target(o2)[0]) == 0.0  # still formula-only, but caller masks non-battle
    # multi-batch shape
    arr = np.concatenate([o, obs_in_battle(block=0, monsters=[(7, 1, False)])], axis=0)
    out = incoming_damage_target(arr)
    assert out.shape == (2,) and abs(float(out[1]) - 7.0 / 70.0) < 1e-6
    print("incoming damage target: ok")


def data_checks():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "aux.npz"
        obs = np.stack([obs_in_battle(block=2, monsters=[(9, 1, False)])[0]] * 5)
        mask = np.zeros((5, N_ACTIONS), bool); mask[:, 0] = True
        np.savez_compressed(p, obs=obs, mask=mask,
                            dmg_target=incoming_damage_target(obs),
                            post_target=np.linspace(0, 1, 5).astype(np.float32))
        data = load_combat_aux_data(p)
        assert data["obs"].shape == (5, OBS_SIZE) and data["mask"].shape == (5, N_ACTIONS)
        o, m, keep, dt, pt = sample_aux_batch(data, 4, compact=True, device=torch.device("cpu"))
        assert o.shape == (4, OBS_SIZE) and m.shape == (4, N_ACTIONS) and dt.shape == (4,) and pt.shape == (4,)
        assert keep is not None and len(keep) == 6
        missing = Path(td) / "missing.npz"
        try:
            load_combat_aux_data(missing)
        except Exception:
            pass
        else:
            raise AssertionError("missing aux data should raise")
    print("human combat aux data loader: ok")


def agent_checks():
    torch.manual_seed(0)
    common = dict(hidden=64, shared=False, attn=False, card_vec=4, hand_set=False, choice_set=False,
                  potion_set=False, transformer=False)
    base = EmbedAgent(**common).eval()
    aux = EmbedAgent(**common, combat_heads=True).eval()
    # copy all shared parameters from base into aux; policy/value outputs must match before any aux training
    missing, unexpected = aux.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(k.startswith(("dmg.", "post_hp.")) for k in missing), (missing, unexpected)
    o = torch.as_tensor(np.stack([obs_in_battle(block=3, monsters=[(8, 2, False)])[0]] * 3), dtype=torch.float32)
    m = torch.zeros(3, N_ACTIONS, dtype=torch.bool); m[:, 0] = True
    with torch.no_grad():
        d0, v0 = base.dist_value(o, m)
        d1, v1 = aux.dist_value(o, m)
        dm, hp = aux.combat_aux(o)
    assert torch.allclose(d0.logits, d1.logits) and torch.allclose(v0, v1)
    assert dm.shape == (3,) and hp.shape == (3,)
    assert bool((dm >= 0).all() and (dm <= 1).all() and (hp >= 0).all() and (hp <= 1).all())
    # gradients must reach both the aux head and the shared policy trunk (aux loss is not a detached readout)
    aux.train()
    dm, hp = aux.combat_aux(o)
    loss = dm.mean() + hp.mean()
    loss.backward()
    assert aux.dmg[2].weight.grad is not None and aux.post_hp[2].weight.grad is not None
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in aux.pi_enc.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in aux.pi_body.parameters())
    print("EmbedAgent combat heads: ok")


if __name__ == "__main__":
    target_checks()
    data_checks()
    agent_checks()
    print("combat aux check: OK")
