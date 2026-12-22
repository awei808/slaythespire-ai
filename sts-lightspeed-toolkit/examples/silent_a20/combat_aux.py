"""Auxiliary combat targets and helpers for EmbedAgent's combat prediction heads.

Two scalar heads read the shared policy trunk during battle:

* ``dmg`` predicts the fraction of max HP that the current visible enemy attack intents would remove
  this turn if the player ended the turn now, after the current block:
      target = clip(max(0, sum(attack_damage * attack_hits) - player_block) / max_hp, 0, 1)
  It is computed from public observation fields only (monster intents + player block + max HP).
* ``post_hp`` predicts the HP fraction left after the current fight.  The supervised source used here is
  the post-2020-11-30 human combat data: each human-fight pre-fight observation is labelled with
  ``clip((hp - human_hp_loss) / max_hp, 0, 1)`` by ``tools/build_combat_aux_data.py``.

The heads are trained only through auxiliary losses on the shared trunk (``ppo.update``); they are not
part of the PPO action distribution and do not change the model's inference path.
"""
from __future__ import annotations

import numpy as np
import torch

from sts_rl import native

L = native.OBS_LAYOUT
G_IN_BATTLE = 7
G_MAX_HP = 1
PL_OFF = L["player"][0]
MO_OFF, MO_ROWS, MO_W = L["monsters"]


def incoming_damage_target(obs):
    """Incoming attack damage fraction of max HP if ending the current turn immediately.

    Accepts an observation array ``[..., OBS_SIZE]`` and returns float32 ``[...]`` in [0, 1].  Only
    public observation fields are read: alive monsters' shown attack damage and hit count (columns 8/9,
    already including strength, Weak, Vulnerable and Surrounded at the moment the intent is shown),
    player block (player column 2), and max HP (global column 1).  Intents with zero damage or hits are
    ignored, as are dead/escaped monsters.
    """
    a = np.asarray(obs, dtype=np.float64)
    lead = a.shape[:-1]
    mon = a[..., MO_OFF:MO_OFF + MO_ROWS * MO_W].reshape(*lead, MO_ROWS, MO_W)
    valid = (mon[..., 0] > 0) & (mon[..., 4] < 0.5)          # occupied and not dead/escaped
    dmg = np.where(valid, np.maximum(mon[..., 8], 0.0), 0.0)
    hits = np.where(valid, np.maximum(mon[..., 9], 0.0), 0.0)
    incoming = (dmg * hits).sum(axis=-1)
    block = np.maximum(a[..., PL_OFF + 2], 0.0)
    max_hp = np.maximum(a[..., G_MAX_HP], 1.0)
    in_battle = a[..., G_IN_BATTLE] > 0.5
    return (np.clip((incoming - block) / max_hp, 0.0, 1.0) * in_battle).astype(np.float32)


def load_combat_aux_data(path):
    """Load ``combat_aux_human_v21.npz`` as CPU tensors for ``ppo.update``.

    Returns a dict with ``obs`` [n, OBS_SIZE] float32, ``mask`` [n, N_ACTIONS] bool, ``dmg_target`` [n],
    and ``post_target`` [n].  The file is produced by ``tools/build_combat_aux_data.py`` from the current
    post-2020-11-30 human fight table.
    """
    z = np.load(path)
    need = ("obs", "mask", "dmg_target", "post_target")
    missing = [k for k in need if k not in z]
    if missing:
        raise KeyError(f"{path}: combat aux data missing arrays {missing}")
    return {
        "obs": torch.from_numpy(np.asarray(z["obs"], dtype=np.float32)),
        "mask": torch.from_numpy(np.asarray(z["mask"], dtype=bool)),
        "dmg_target": torch.from_numpy(np.asarray(z["dmg_target"], dtype=np.float32)),
        "post_target": torch.from_numpy(np.asarray(z["post_target"], dtype=np.float32)),
    }


def sample_aux_batch(data, batch, compact, device):
    """Sample a random batch of human-fight states for the auxiliary combat heads.

    Returns (obs, mask, keep, dmg_target, post_target) with obs/mask/targets on ``device`` and ``keep`` the
    compact token layout of the sampled observations (None when compact is off).
    """
    n = int(data["obs"].shape[0])
    k = min(int(batch), n)
    if k <= 0:
        raise ValueError("empty combat aux data")
    idx = torch.randint(0, n, (k,))
    obs_cpu = data["obs"][idx]
    mask_cpu = data["mask"][idx]
    from agent import token_keep  # local import avoids an agent <-> combat_aux cycle at import time
    keep = token_keep(obs_cpu.numpy()) if compact else None
    return (obs_cpu.to(device), mask_cpu.to(device), keep,
            data["dmg_target"][idx].to(device), data["post_target"][idx].to(device))
