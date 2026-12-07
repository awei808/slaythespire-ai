"""A batched environment of single fights from human scenarios (see human_fights.py).

The native VecEnv owns the simulator and cycles the scenarios; this class only turns each finished fight into a
resource cost and a reward.  Reward at a fight's end:

    cost(player) = hp_lost / max_hp + potion_weight * potions_used
    reward       = cost_weight * (human_cost - player_cost) + win_bonus * (+1 win / -1 loss)
                   - step_penalty on every step, - timeout_penalty on a max_steps cut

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


class CombatEnv:
    def __init__(self, scenarios, n=2048, threads=16, max_steps=200, record=False,
                 cost_weight=1.0, potion_weight=0.2, win_bonus=1.0, step_penalty=0.002, timeout_penalty=1.0):
        if not scenarios:
            raise ValueError("no scenarios")
        self.scenarios = scenarios
        self.n = n
        self.cost_weight = cost_weight
        self.potion_weight = potion_weight
        self.win_bonus = win_bonus
        self.step_penalty = step_penalty
        self.timeout_penalty = timeout_penalty
        self.human_hp = np.array([float(s["hp"]) for s in scenarios], np.float64)
        self.human_hp_loss = np.array([max(0.0, float(s["human_hp_loss"])) for s in scenarios], np.float64)
        self.human_max_hp = np.array([max(1.0, float(s["max_hp"])) for s in scenarios], np.float64)
        self.human_potions = np.array([float(s.get("human_potions", 0)) for s in scenarios], np.float64)
        self.v = native.VecEnv(n, 20, threads, max_steps, True, record, "SILENT")
        self.v.set_combat_scenarios(scenarios)
        self.record = record
        self.metrics = []          # (scenario, won, hp_lost/max_hp, potions, human_cost, player_cost)

    def step(self, actions):
        before_scenario = self.v.scenario.copy()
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
            potions = np.maximum(0, before_potions[ended] - final_potions)
            player_cost = hp_loss / before_max[ended] + self.potion_weight * potions
            human_cost = (self.human_hp_loss[scen] / self.human_max_hp[scen]
                          + self.potion_weight * self.human_potions[scen])
            won = self.v.won[ended].astype(bool)
            r = self.cost_weight * (human_cost - player_cost) + self.win_bonus * np.where(won, 1.0, -1.0)
            r = r - np.where(trunc[ended], self.timeout_penalty, 0.0)
            rew[ended] = r.astype(np.float32)
            if self.record:
                for j, i in enumerate(ended):
                    self.metrics.append((int(scen[j]), bool(won[j]), float(hp_loss[j] / before_max[i]),
                                         int(potions[j]), float(human_cost[j]), float(player_cost[j])))
        info = {"scenario": before_scenario, "ended": ended, "rew": rew}
        return rew, term, trunc, info

    def summary(self):
        if not self.metrics:
            return {}
        a = np.asarray([[m[1], m[2], m[3], m[4], m[5]] for m in self.metrics], np.float64)
        return {"fights": len(self.metrics), "win": float(a[:, 0].mean()),
                "hp_frac": float(a[:, 1].mean()), "potions": float(a[:, 2].mean()),
                "human_cost": float(a[:, 3].mean()), "player_cost": float(a[:, 4].mean()),
                "better": float((a[:, 4] < a[:, 3]).mean())}
