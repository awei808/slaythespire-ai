"""One rollout of samples (``collect``) and its advantages and value targets (``returns``)."""
import numpy as np
import torch

from sts_rl import N_ACTIONS, OBS_SIZE

from agent import no_unpick, token_keep
from tree import context


class Rollout:
    """The samples of one rollout. Observations and masks stay on the CPU (they are the big part); the rest is on the device."""

    def __init__(self, T, n, device):
        self.T, self.n = T, n
        self.obs = np.empty((T, n, OBS_SIZE), np.float32)
        self.mask = np.empty((T, n, N_ACTIONS), np.uint8)
        dev = lambda *s, **kw: torch.zeros(*s, device=device, **kw)  # noqa: E731
        self.act = dev(T, n, dtype=torch.int64)
        self.logp, self.v, self.rew, self.cut_v, self.trunc_v = (dev(T, n) for _ in range(5))
        self.cut, self.term, self.trunc = (dev(T, n, dtype=torch.bool) for _ in range(3))
        self.coh = torch.full((T, n), -1, dtype=torch.int64, device=device)   # fork state (group id) of a sample
        # Macro-W targets: final floor / 56 for the out-of-combat samples of vanilla runs that ended in this rollout
        # (the modifier is not in the OOC observation). Filled by collect; a run still running stays masked.
        self.w_target = np.zeros((T, n), np.float32)
        self.w_mask = np.zeros((T, n), bool)
        self.prior = None   # [T, n, N_ACTIONS] when a soft BC prior is used: computed once per rollout, not per PPO pass


def autocast(device, amp):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda")


def states(v, node, device):
    """The distinct states among the slots': their observations and masks (one row each) and each slot's row."""
    _, first, inv = np.unique(node, return_index=True, return_inverse=True)
    o = torch.as_tensor(v.obs[first], device=device)
    m = torch.as_tensor(v.mask[first], dtype=torch.bool, device=device)
    return o, m, torch.as_tensor(inv, device=device), first, inv


@torch.no_grad()
def collect(env, tree, agent, ro, amp, device, check=False, compact=False, ooc=None, bc_prior=None, bc_beta=0.0):
    """Play one rollout with the current policy into ``ro`` (the observation normaliser is left as it is: the samples
    and their update have to see the same inputs). compact: leave out the empty token slots (the same output).
    ooc: optional out-of-combat mask (campfire / card reward), applied before the forward.
    Returns the values of the last states, the number of forks, the runs that finished, the share of forward passes
    saved by slots sharing a state, and (forks, fights entered) by what the slots were doing (out of combat, normal,
    elite, boss)."""
    v, T = env.native, ro.T
    ro.coh.fill_(-1)                 # this rollout's marks only
    ro.cut.zero_()
    ro.w_target.fill(0)
    ro.w_mask.fill(False)
    if bc_prior is not None and bc_beta:
        if ro.prior is None or ro.prior.shape != (T, ro.n, N_ACTIONS):
            ro.prior = np.zeros((T, ro.n, N_ACTIONS), np.float32)
    else:
        ro.prior = None
    run_start = np.zeros(ro.n, np.int64)   # first sample of the run each slot is in now (0 = before this rollout)
    forks, eps, uniq, by = 0, [], 0, np.zeros((2, 4), np.int64)   # forks, and fights entered: by what the slots are doing
    for t in range(T):
        o, m, row, first, inv = states(v, tree.node, device)      # one state, one forward: the shared-prefix reuse
        uniq += len(first)
        if check:
            assert (v.obs == v.obs[first][inv]).all(), "slots sharing a node id do not share a state"
        m = no_unpick(o, m)
        ooc_m = None
        if ooc is not None:
            ooc.apply(o, m)
            ooc_m = m
        with autocast(device, amp):
            dist, val = agent.dist_value(o, m, keep=token_keep(v.obs[first]) if compact else None)
        logp_u, v_u = dist.logits, val.float()
        if bc_prior is not None and bc_beta:
            # A KL-style soft prior: adding beta * log p_human to the logits biases the sampled policy toward the human
            # out-of-combat choice without masking anything. PPO still sees these log-probs, so it can move away.
            lp = bc_prior.log_prior(v.obs[first], ooc_m if ooc_m is not None else v.mask[first])
            logp_u = torch.log_softmax(logp_u.float() + bc_beta * lp, -1)
            dist = torch.distributions.Categorical(logits=logp_u)

        ctx = context(v.obs)
        plan = tree.plan(v.mask.sum(1), ctx)
        if plan is not None:
            src, dst, gi = plan
            by[0] += np.bincount(ctx[src], minlength=4)
            s_t, d_t = (torch.as_tensor(x, device=device) for x in (src, dst))
            v_all = v_u.index_select(0, row)
            ro.cut[t - 1, d_t], ro.cut_v[t - 1, d_t] = True, v_all[d_t]   # what the cut branches bootstrap from
            env.fork(src, dst)
            run_start[dst] = run_start[src]
            tree.forked(src, dst, gi)
            row = row.clone()                      # the copies share the survivor's forward pass
            row[d_t] = row[s_t]
            if ro.prior is not None:
                ro.prior[t] = lp.index_select(0, row).cpu().numpy()   # after the fork: PPO reads this, not a recompute
            mem = torch.as_tensor(tree.members(gi), device=device)
            ro.coh[t, mem] = torch.as_tensor(np.repeat(gi, tree.k), device=device)
            forks += len(gi)
        elif ro.prior is not None:
            ro.prior[t] = lp.index_select(0, row).cpu().numpy()       # no fork: the prior of each current state

        dist = torch.distributions.Categorical(logits=logp_u.index_select(0, row))
        act = dist.sample()
        ro.logp[t], ro.v[t], ro.act[t] = dist.log_prob(act), v_u.index_select(0, row), act
        # After the fork: the states and masks the actions are taken in.  With --ooc the mask the policy sampled
        # from is the OOC-masked one, so store that mask (mapped through ``row`` after any fork); PPO's update
        # recomputes log-probs from ro.mask and must see the same legal-action set as the rollout.
        ro.obs[t] = v.obs
        ro.mask[t] = (ooc_m.index_select(0, row).byte().cpu().numpy() if ooc_m is not None else v.mask)
        a = act.cpu().numpy()
        _, rew, term, trunc, info = env.step(a.astype(np.int32))
        eps += info["episodes"]
        for ep in info["episodes"]:                 # the run's final floor labels its OOC samples in this rollout
            i = int(ep["slot"])
            t0 = int(run_start[i])
            is_ooc = ro.obs[t0:t + 1, i, 7] == 0
            if int(ep.get("modifier", 0)) == 0:      # W is a vanilla-run readout; the modifier is not in the OOC obs
                ro.w_target[t0:t + 1, i] = np.where(is_ooc, float(ep["floor"]) / 56.0, 0.0)
                ro.w_mask[t0:t + 1, i] = is_ooc
            run_start[i] = t + 1
        ro.rew[t] = torch.as_tensor(rew, device=device)
        ro.term[t], ro.trunc[t] = torch.as_tensor(term, device=device), torch.as_tensor(trunc, device=device)
        if trunc.any():                             # max_steps: over, but not lost
            i = torch.as_tensor(np.flatnonzero(trunc), device=device)
            with autocast(device, amp):
                ro.trunc_v[t, i] = agent.value(torch.as_tensor(v.final_obs[np.flatnonzero(trunc)], device=device)).float()
        ended = term | trunc
        tree.alive[ended] = False
        entered = tree.stepped(a, ended, v.obs[:, 7] > 0)
        if entered.any():                            # one count per fight of a line, not per branch in it
            e = entered.reshape(-1, tree.k)
            first = np.flatnonzero(e.any(1)) * tree.k + e[e.any(1)].argmax(1)
            by[1] += np.bincount(context(v.obs)[first], minlength=4)

    o, _, row, first, _ = states(v, tree.node, device)
    with autocast(device, amp):
        v_last = agent.value(o, keep=token_keep(v.obs[first]) if compact else None).float().index_select(0, row)
    return v_last, forks, eps, 1 - uniq / (T * ro.n), by


def returns(ro, v_last, k, gamma, lam, prior):
    """Advantages and value targets (GAE).

    At a fork state the branches give k returns of one state. An action's advantage there is its branch's return against
    the other branches' returns, with the critic's value weighing in as ``prior`` members (any action-free baseline
    keeps the gradient unbiased; the siblings cut the variance of the critic alone). The value target of that state is
    the mean of the k returns. Also returns, over the fork-state samples: their count, sum (G - V)^2 and sum (G - b)^2.
    """
    next_v = torch.cat([ro.v[1:], v_last[None]])
    cont = torch.ones_like(ro.rew)
    next_v[ro.cut], cont[ro.cut] = ro.cut_v[ro.cut], 0          # cut by the next fork: bootstrap from the branch's last state
    next_v[ro.trunc], cont[ro.trunc] = ro.trunc_v[ro.trunc], 0  # max_steps: over, but not lost
    next_v[ro.term], cont[ro.term] = 0, 0                    # game over: nothing after, and the next run is another episode
    adv, vt = torch.zeros_like(ro.rew), torch.empty_like(ro.rew)
    a_next = torch.zeros(ro.n, device=ro.rew.device)
    cmp = torch.zeros(3, device=ro.rew.device)
    for t in reversed(range(ro.T)):
        f = gamma * lam * cont[t] * a_next
        g = ro.rew[t] + gamma * next_v[t] + f                  # this sample's lambda-return
        vt[t] = g
        delta = g - ro.v[t]
        c = ro.coh[t] >= 0
        if k > 1 and c.any():
            ids, g_c, v_c = ro.coh[t][c], g[c], ro.v[t][c]
            s = torch.zeros(ro.n // k, device=g.device).index_add_(0, ids, g_c)   # the branches' returns, per fork state
            b = (prior * v_c + s[ids] - g_c) / (prior + k - 1)
            delta[c], vt[t][c] = g_c - b, s[ids] / k
            cmp += torch.stack((c.sum().float(), ((g_c - v_c) ** 2).sum(), ((g_c - b) ** 2).sum()))
        a_next = delta                                    # A_t = G_t - V_t (or the sibling baseline at a fork state)
        adv[t] = a_next
    return adv, vt, cmp
