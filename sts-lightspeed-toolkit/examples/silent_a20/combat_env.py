"""A batched environment of single fights from human scenarios (see human_fights.py).

The native VecEnv owns the simulator and cycles the scenarios; this class only turns each finished fight into a
resource cost and a reward.  Reward at a fight's end:

    cost(player) = hp_lost / max_hp + potion_weight * potions_used
    reward       = cost_weight * (human_cost - player_cost) + win_bonus * (+1 win / -1 loss)
                   - hp_penalty * max(0, hp_lost - (human_hp_lost + hp_margin)) / max_hp
                   - step_penalty on every step, - timeout_penalty on a max_steps cut

The relative cost term is unchanged.  The margin term is an extra threshold penalty on absolute HP: losing up to
``hp_margin`` HP more than the human did in the same fight costs nothing, and every HP beyond that is charged
``hp_penalty`` per max HP.  ``pass4`` in the metrics is that gate (``hp_lost <= human_hp_lost + hp_margin``) and is
meant to be read with the default ``hp_margin=4``.

Human fights are all wins; a loss is therefore always worse than the human line.
"""
import json

import numpy as np
import torch

from sts_rl import native

G_POTIONS = 17
N_POTION_SLOTS = 5


def load_scenarios(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def _label(names, value):
    """Human-readable bucket key: the table name for an id column, the plain value otherwise."""
    try:
        i = int(value)
    except (TypeError, ValueError):
        return str(value)
    if names is not None and 0 <= i < len(names):
        return str(names[i])
    return str(i)


class CombatEnv:
    def __init__(self, scenarios, n=2048, threads=16, max_steps=200, record=False,
                 cost_weight=1.0, potion_weight=0.2, win_bonus=1.0, step_penalty=0.002, timeout_penalty=1.0,
                 hp_margin=4.0, hp_penalty=1.0):
        if not scenarios:
            raise ValueError("no scenarios")
        self.n = n
        self.max_steps = int(max_steps)
        self.cost_weight = cost_weight
        self.potion_weight = potion_weight
        self.win_bonus = win_bonus
        self.step_penalty = step_penalty
        self.timeout_penalty = timeout_penalty
        self.hp_margin = float(hp_margin)
        self.hp_penalty = float(hp_penalty)
        self.v = native.VecEnv(n, 20, threads, max_steps, True, record, "SILENT")
        self.record = record
        # (scenario, won, hp_lost/max_hp, potions, human_cost, player_cost,
        #  hp_lost, human_hp_lost, pass4)   -- the first six fields keep the old order
        self.metrics = []
        self.scenarios = []
        self.scenario_of_slot = np.zeros(0, np.int64)
        self.set_scenarios(scenarios)

    def set_scenarios(self, scenarios):
        """Use this scenario list; ``scenario`` in the metrics is an index into it."""
        if not scenarios:
            raise ValueError("no scenarios")
        self.scenarios = list(scenarios)
        self.human_hp = np.array([float(s["hp"]) for s in self.scenarios], np.float64)
        self.human_hp_loss = np.array([max(0.0, float(s["human_hp_loss"])) for s in self.scenarios], np.float64)
        self.human_max_hp = np.array([max(1.0, float(s["max_hp"])) for s in self.scenarios], np.float64)
        self.human_potions = np.array([float(s.get("human_potions", 0)) for s in self.scenarios], np.float64)
        self.install(np.arange(len(self.scenarios)))

    def install(self, order):
        """Start the batch on the given scenario indices (a subset or a permutation of ``self.scenarios``).

        The native batch puts slot i on ``order[i % len(order)]`` and advances to the next entry when a fight ends.
        Metrics always store the index into ``self.scenarios``, so evaluation can cover a list longer than the batch
        in chunks of ``n`` slots.
        """
        order = np.asarray(order, np.int64).reshape(-1)
        if order.size == 0:
            raise ValueError("empty scenario order")
        self.scenario_of_slot = order
        self.v.set_combat_scenarios([self.scenarios[int(i)] for i in order])

    def step(self, actions):
        before_scenario = self.scenario_of_slot[self.v.scenario]
        # obs hp is after at-battle-start relic heals; the human cost is measured from the pre-relic floor hp
        before_hp = self.human_hp[before_scenario]
        before_max = np.maximum(self.v.obs[:, 1], 1.0)
        before_potions = (self.v.obs[:, G_POTIONS:G_POTIONS + N_POTION_SLOTS] > 0).sum(1)
        self.v.step(np.asarray(actions, np.int32))
        term, trunc = self.v.terminated.copy(), self.v.truncated.copy()
        ended = np.flatnonzero(term | trunc)
        rew = np.full(self.n, -self.step_penalty, np.float32)
        if len(ended):
            scen = before_scenario[ended]
            final_hp = self.v.final_obs[ended, 0]
            final_max = np.maximum(self.v.final_obs[ended, 1], 1.0)
            final_potions = (self.v.final_obs[ended, G_POTIONS:G_POTIONS + N_POTION_SLOTS] > 0).sum(1)
            hp_loss = np.maximum(0.0, before_hp[ended] - final_hp)
            human_hp_loss = self.human_hp_loss[scen]
            potions = np.maximum(0, before_potions[ended] - final_potions)
            player_cost = hp_loss / before_max[ended] + self.potion_weight * potions
            human_cost = (human_hp_loss / self.human_max_hp[scen]
                          + self.potion_weight * self.human_potions[scen])
            won = self.v.won[ended].astype(bool)
            r = self.cost_weight * (human_cost - player_cost) + self.win_bonus * np.where(won, 1.0, -1.0)
            # threshold penalty: absolute HP lost beyond the human loss plus the margin, per max hp
            r -= self.hp_penalty * np.maximum(0.0, hp_loss - human_hp_loss - self.hp_margin) / before_max[ended]
            r = r - np.where(trunc[ended], self.timeout_penalty, 0.0)
            rew[ended] = r.astype(np.float32)
            pass4 = hp_loss <= human_hp_loss + self.hp_margin
            if self.record:
                for j, i in enumerate(ended):
                    self.metrics.append((int(scen[j]), bool(won[j]), float(hp_loss[j] / before_max[i]),
                                         int(potions[j]), float(human_cost[j]), float(player_cost[j]),
                                         float(hp_loss[j]), float(human_hp_loss[j]), bool(pass4[j])))
        info = {"scenario": before_scenario, "ended": ended, "rew": rew}
        return rew, term, trunc, info

    def summary(self):
        if not self.metrics:
            return {}
        a = np.asarray([m[1:6] for m in self.metrics], np.float64)
        b = np.asarray([m[6:9] for m in self.metrics], np.float64)
        out = {"fights": len(self.metrics), "win": float(a[:, 0].mean()),
               "hp_frac": float(a[:, 1].mean()), "potions": float(a[:, 2].mean()),
               "human_cost": float(a[:, 3].mean()), "player_cost": float(a[:, 4].mean()),
               "better": float((a[:, 4] < a[:, 3]).mean()),
               "hp_loss_abs": float(b[:, 0].mean()), "human_hp_loss_abs": float(b[:, 1].mean()),
               "zero_loss": float((b[:, 0] == 0).mean()), "hp_le3": float((b[:, 0] <= 3).mean()),
               "pass4": float(b[:, 2].mean())}
        for key, names in (("act", None), ("room", native.ROOM_NAMES), ("encounter", native.ENCOUNTER_NAMES)):
            groups = self.summary_by(key)
            if groups:
                out["by_" + key] = groups
        return out

    def summary_by(self, key):
        """Same means as summary(), grouped by a scenario field: ``act``, ``room`` or ``encounter``."""
        names = {"room": native.ROOM_NAMES, "encounter": native.ENCOUNTER_NAMES}.get(key)
        groups = {}
        for m in self.metrics:
            k = _label(names, self.scenarios[m[0]].get(key))
            groups.setdefault(k, []).append(m)
        out = {}
        for k in sorted(groups):
            ms = groups[k]
            a = np.asarray([m[1:6] for m in ms], np.float64)
            b = np.asarray([m[6:9] for m in ms], np.float64)
            out[k] = {"fights": len(ms), "win": float(a[:, 0].mean()), "hp_frac": float(a[:, 1].mean()),
                      "hp_loss_abs": float(b[:, 0].mean()), "human_hp_loss_abs": float(b[:, 1].mean()),
                      "zero_loss": float((b[:, 0] == 0).mean()), "hp_le3": float((b[:, 0] <= 3).mean()),
                      "pass4": float(b[:, 2].mean())}
        return out
