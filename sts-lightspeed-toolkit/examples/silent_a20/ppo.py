"""The PPO update over one rollout, and a check of the pieces (``python ppo.py``)."""
import numpy as np
import torch

from sts_rl import N_ACTIONS, OBS_SIZE

from agent import L, no_unpick, quantize, token_keep
from combat_aux import incoming_damage_target, sample_aux_batch
from rollout import Rollout, returns
from tree import Tree


FIXED_TOKENS = 6     # cls, global, the three pooled piles (deck/discard/exhaust), the flat observation
DENSE_TOKENS = 194   # the same plus every slot of every variable group, including one token per draw-pile card


def batch_key(ro):
    """Alike states next to each other inside a minibatch: in battle or not, then relics, then choices. It only orders
    the samples (the optimizer step is the minibatch either way), and lets compact batches be shorter. Returns the key
    and each state's own token count (``FIXED_TOKENS`` plus the slots it fills): a batch's tokens are never more than
    the largest state's."""
    o = ro.obs

    def filled(name, rows):
        off, _, w = L[name]
        return (o[..., off:off + rows * w].reshape(*o.shape[:2], rows, w)[..., 0] > 0).sum(-1)

    relics, choices = filled("relics", L["relics"][1]), filled("choices", L["choices"][1])
    tokens = (FIXED_TOKENS + relics + filled("hand", 10) + filled("monsters", 5) + choices
              + (o[..., 17:22] > 0).sum(-1) + filled("draw", L["draw"][1]))
    dev = ro.rew.device
    return (torch.as_tensor((o[..., 7] > 0) * 1000 + relics * 10 + choices, dtype=torch.int64, device=dev).reshape(-1),
            torch.as_tensor(tokens, dtype=torch.int64, device=dev).reshape(-1))


def slices(n, tc, micro, budget):
    """Where to cut a sorted minibatch of ``n`` samples into micro-batches: up to ``micro`` samples, and (``budget`` > 0
    and per-state token counts ``tc`` given) at most ``budget`` samples x tokens, a micro-batch's tokens being the
    largest count among its states. Heavy states of a late run (twenty relics and more) go fewer to a forward: the
    memory stays where it was. Yields (start, size)."""
    u = 0
    while u < n:
        k = min(micro, n - u)
        if budget and tc is not None:
            fits = torch.arange(1, k + 1, device=tc.device) * torch.cummax(tc[u:u + k], 0).values <= budget
            k = max(64, int(fits.nonzero()[-1]) + 1) if fits.any() else 64
        yield u, k
        u += k


def update(agent, opt, ro, adv, vt, tr, micro, amp, device, compact=False, budget=0, graphs=None,
           bc_prior=None, bc_beta=0.0, prior=None, aux_data=None, aux_batch=256):
    """``epochs`` PPO passes over the rollout, in minibatches gathered from ``micro`` samples at a time (the minibatch
    is the optimizer's batch; a micro-batch is what fits next to the activations). The advantages are normalised over
    the rollout. compact: leave out the empty token slots (the same output), alike states in one micro-batch, at most
    ``budget`` samples x tokens in one. graphs: a ``GraphedPolicy``; the model then runs from a captured CUDA graph for
    the micro-batch's layout (bf16, the same numbers to rounding). Returns the means over the passes: policy loss,
    value loss, entropy, approx. KL of the new policy from the sampling one, the share of samples past the clip, and
    what the micro-batches held (tokens per sample, the smallest micro-batch, the mean one)."""
    N = ro.T * ro.n
    adv = adv.reshape(N)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    act, logp_old, vt = ro.act.reshape(N), ro.logp.reshape(N), vt.reshape(N)
    obs, mask = ro.obs.reshape(N, OBS_SIZE), ro.mask.reshape(N, N_ACTIONS)
    key, tc = batch_key(ro) if compact else (None, None)
    clip = tr["clip"]
    dmg_w = float(tr.get("aux_dmg_weight", 0.0) or 0.0)
    hp_w = float(tr.get("aux_hp_weight", 0.0) or 0.0)
    aux_active = bool(dmg_w > 0 or hp_w > 0)
    if aux_active:
        if not getattr(agent, "combat_heads", False):
            raise ValueError("aux weights need a model built with combat_heads=True")
        if graphs is not None:
            raise ValueError("combat auxiliary heads need the eager update path (--no-graphs)")
        if hp_w > 0 and aux_data is None:
            raise ValueError("aux_hp_weight needs human combat aux data")
    sums, aux_sums, total = torch.zeros(5, device=device), torch.zeros(2, device=device), 0
    tokens, smallest, batches = 0, N, 0
    for _ in range(tr["epochs"]):
        perm = torch.randperm(N, device=device)
        for s in range(0, N, tr["minibatch"]):
            mb = perm[s:s + tr["minibatch"]]
            if key is not None:
                mb = mb[torch.argsort(key[mb])]
            tc_mb = tc[mb] if tc is not None else None     # this minibatch's own token counts, in its own order
            opt.zero_grad(set_to_none=True)
            for u, k in slices(len(mb), tc_mb, micro, budget):
                b = mb[u:u + k]
                i = b.cpu().numpy()
                oi = obs[i]
                o = torch.as_tensor(oi, device=device)
                m = no_unpick(o, torch.as_tensor(mask[i], dtype=torch.bool, device=device))
                keep = quantize(token_keep(oi)) if compact else None
                tokens, smallest, batches = tokens + len(b) * (FIXED_TOKENS + sum(keep) if compact else DENSE_TOKENS), min(smallest, len(b)), batches + 1
                if bc_beta and prior is not None:
                    lp = torch.as_tensor(prior.reshape(-1, N_ACTIONS)[i], device=device)
                elif bc_prior is not None and bc_beta:
                    lp = bc_prior.log_prior(oi, mask[i])
                else:
                    lp = None
                dmg_pred = None
                if graphs is not None:
                    logits, v = graphs(o, m, keep)
                    if lp is not None:
                        logits = logits.float() + bc_beta * lp
                    logp, v = torch.log_softmax(logits, -1), v.float()
                    ent = -(logp.exp() * logp).sum(-1)          # 0 x -1e9 is 0: the masked actions add nothing
                else:
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                        if aux_active and dmg_w > 0:
                            dist, v, dmg_pred, _post_pred = agent.dist_value_aux(o, m, keep=keep)
                        else:
                            dist, v = agent.dist_value(o, m, keep=keep)
                    logits = dist.logits.float() + (bc_beta * lp if lp is not None else 0.0)
                    logp = torch.log_softmax(logits, -1)
                    ent, v = -(logp.exp() * logp).sum(-1), v.float()
                a, old = adv[b], logp_old[b]
                new = logp.gather(1, act[b][:, None]).squeeze(1)      # the new log-probs of the sampled actions
                ratio = (new - old).exp()
                pg = -torch.minimum(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a).mean()
                vl = ((v - vt[b]) ** 2).mean()
                loss = pg + 0.5 * tr["vf"] * vl - tr["ent"] * ent.mean()
                aux_d = torch.zeros((), device=device)
                aux_h = torch.zeros((), device=device)
                if aux_active:
                    if dmg_w > 0:
                        # Score this turn's visible enemy attack fraction (minus current block) on rollout states.
                        target_np = incoming_damage_target(oi)
                        battle_np = (oi[:, 7] > 0).astype(np.float32)
                        if battle_np.sum() > 0:
                            tgt = torch.as_tensor(target_np, device=device)
                            bm = torch.as_tensor(battle_np, device=device)
                            aux_d = ((dmg_pred - tgt) ** 2 * bm).sum() / bm.sum().clamp(min=1)
                            loss = loss + dmg_w * aux_d
                    if aux_data is not None and (dmg_w > 0 or hp_w > 0):
                        # Human combat data: pre-fight states -> incoming damage target and post-fight HP target.
                        o_a, m_a, keep_a, t_d, t_p = sample_aux_batch(aux_data, aux_batch, compact, device)
                        d_a, p_a = agent.combat_aux(o_a, keep=keep_a)
                        if dmg_w > 0:
                            ld = ((d_a - t_d) ** 2).mean()
                            aux_d = aux_d + ld
                            loss = loss + dmg_w * ld
                        if hp_w > 0:
                            aux_h = ((p_a - t_p) ** 2).mean()
                            loss = loss + hp_w * aux_h
                loss.mul_(len(b) / len(mb)).backward()
                with torch.no_grad():   # what the pass saw, each micro-batch at its weight in the minibatch
                    sums += len(b) * torch.stack((pg, vl, ent.mean(), (old - new).mean(),
                                                  ((ratio - 1).abs() > clip).float().mean()))
                    aux_sums[0] += len(b) * aux_d
                    aux_sums[1] += len(b) * aux_h
                total += len(b)
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
            opt.step()
    return ((sums / total).tolist() + [tokens / total, smallest, total / batches,
                                        float(aux_sums[0] / total), float(aux_sums[1] / total)])


def macro_update(agent, opt_w, ro, device, compact=False, epochs=1, batch=512):
    """Fit the macro-W readout (agent.w) on the out-of-combat samples of runs that ended during the rollout. The body is
    detached: W reads the policy's representation and is trained from the run's final floor, while PPO owns the trunk.
    Returns the mean absolute error in floors, or None when too few labelled samples are in this rollout."""
    flat = ro.w_mask.reshape(-1)
    idx = np.flatnonzero(flat)
    if not len(idx):
        return None
    obs = ro.obs.reshape(-1, OBS_SIZE)[idx]
    target = torch.as_tensor(ro.w_target.reshape(-1)[idx], device=device)
    for _ in range(max(1, epochs)):
        perm = torch.randperm(len(idx), device=device)
        for s in range(0, len(idx), batch):
            b = perm[s:s + batch].cpu().numpy()
            o = torch.as_tensor(obs[b], device=device)
            pred = agent.macro(o, keep=token_keep(obs[b]) if compact else None, detach_body=True)
            loss = ((pred - target[b]) ** 2).mean()
            opt_w.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.w.parameters(), 1.0)
            opt_w.step()
    err, count = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            b = np.arange(s, min(s + batch, len(idx)))
            ob = obs[b]
            pred = agent.macro(torch.as_tensor(ob, device=device),
                               keep=token_keep(ob) if compact else None, detach_body=True)
            err += float((pred - target[b]).abs().sum())
            count += len(b)
    return err / max(count, 1) * 56.0


def selftest():
    """returns(): plain GAE against a per-slot reference, the sibling difference against its definition. Tree: the plan."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator(device=device).manual_seed(0)
    gamma, lam, atol = 0.99, 0.95, 1e-4

    T, n = 9, 64
    ro = Rollout(T, n, device)
    for name in ("rew", "v", "cut_v", "trunc_v"):
        getattr(ro, name).normal_(generator=g)
    v_last = torch.randn(n, generator=g, device=device)
    ro.cut.bernoulli_(0.1, generator=g)
    ro.term.bernoulli_(0.05, generator=g)
    ro.trunc.bernoulli_(0.05, generator=g)
    ro.trunc &= ~ro.term
    adv, vt, cmp = returns(ro, v_last, 1, gamma, lam, 1.0)
    assert cmp.sum() == 0
    # straight from the definition, no recursion: A_t = sum_l (gamma * lam)^l * delta_{t+l} along the sample's own run
    for i in range(n):
        d, go = [], []
        for t in range(T):
            if ro.term[t, i]:
                nxt, on = 0.0, False
            elif ro.trunc[t, i]:
                nxt, on = ro.trunc_v[t, i].item(), False
            elif ro.cut[t, i]:
                nxt, on = ro.cut_v[t, i].item(), False
            else:
                nxt, on = (v_last[i] if t == T - 1 else ro.v[t + 1, i]).item(), True
            d.append(ro.rew[t, i].item() + gamma * nxt - ro.v[t, i].item())   # the TD error
            go.append(on)
        for t in range(T):
            a, w, s = 0.0, 1.0, t
            while True:
                a += w * d[s]
                if s == T - 1 or not go[s]:
                    break
                w, s = w * gamma * lam, s + 1
            assert abs(adv[t, i].item() - a) < atol and abs(vt[t, i].item() - (a + ro.v[t, i].item())) < atol, (t, i)
    print(f"returns: plain GAE (ends, max_steps cuts, fork cuts) matches its definition on {T} x {n} samples")

    k, prior = 4, 1.0
    ro = Rollout(3, k, device)
    ro.rew.normal_(generator=g)
    ro.v.normal_(generator=g)
    v_last = torch.randn(k, generator=g, device=device)
    ro.coh[1] = 0                                   # the whole group forked before tick 1
    adv, vt, cmp = returns(ro, v_last, k, gamma, lam, prior)
    a2 = ro.rew[2] + gamma * v_last - ro.v[2]
    g1 = ro.rew[1] + gamma * ro.v[2] + gamma * lam * a2
    b = (prior * ro.v[1] + g1.sum() - g1) / (prior + k - 1)
    assert torch.allclose(adv[1], g1 - b, atol=atol) and torch.allclose(vt[1], g1.sum() / k, atol=atol)
    assert torch.allclose(adv[2], a2, atol=atol) and int(cmp[0]) == k
    f0 = gamma * lam * adv[1]
    assert torch.allclose(adv[0], ro.rew[0] + gamma * ro.v[1] + f0 - ro.v[0], atol=atol)   # and backs up the line
    assert torch.allclose(cmp[2], ((g1 - b) ** 2).sum()) and torch.allclose(cmp[1], ((g1 - ro.v[1]) ** 2).sum())
    print("returns: at a fork state the advantage is the branch against the other branches, the target their mean;"
          " it backs up the line")

    tree = Tree(8, 4, 3, 0)
    nv, seen = np.array([4, 1, 1, 1, 2, 2, 2, 2]), 0
    for _ in range(50):          # the survivor is drawn: whatever comes back has to be a sound fork plan
        tree.age[:] = 2
        p = tree.plan(nv)
        if p is None:
            continue
        src, dst, gi = p
        assert not set(dst) & set(src) and len(src) == len(dst) == 3 * len(gi)
        assert all(nv[s] >= 2 for s in src) and all(d // 4 == s // 4 for d, s in zip(dst, src))
        assert 1 in gi            # every member of group 1 has a choice: it always forks
        seen += 0 in gi           # group 0 forks only when slot 0, its one member with a choice, is the survivor
    assert seen, "group 0 never forked"
    tree = Tree(4, 4, 2, 0)
    tree.age[:] = 1
    assert tree.plan(np.array([1, 1, 1, 1])) is None, "no state with a choice: no fork"
    tree.alive[:] = [False, True, False, False]
    assert tree.plan(np.array([5, 5, 5, 5]))[0][0] == 1, "the live member carries the line on"
    tree.alive[:] = False
    assert tree.plan(np.array([5, 5, 5, 5])) is not None, "the line is gone: a member starts the next one"
    print("tree: forks fall on states with a choice, sources and destinations are disjoint, a live line is kept")

    nv = np.array([3, 3, 3, 3])
    tree = Tree(4, 4, (16, 16, 12, 8), 0, start_gap=6)
    for kind in range(4):                           # plan() counts the group's step first: one below is "not yet"
        ctx = np.full(4, kind)
        tree.forked_in[:] = -1                      # the group has not forked in this fight
        tree.age[:] = 4
        assert tree.plan(nv, ctx) is None, "a fight not forked in yet waits for the start gap"
        tree.age[:] = 5
        tree.forked(*tree.plan(nv, ctx))             # the first state with a choice: no fight goes by without a fork
    for kind, gap in ((0, 16), (1, 16), (2, 12), (3, 8)):   # then the interval of what the survivor is doing
        ctx = np.full(4, kind)
        tree.age[:] = gap - 2
        assert tree.plan(nv, ctx) is None, kind
        tree.age[:] = gap - 1
        tree.forked(*tree.plan(nv, ctx))
    assert tree.stepped(np.zeros(4, int), np.zeros(4, bool), np.array([True] * 4)).all()   # a new fight begins
    tree.age[:] = 4                                 # too close to the last fork for the start rule
    assert tree.plan(nv, np.full(4, 3)) is None
    tree.age[:] = 5                                 # a boss fight, 6 steps on: the start rule fires (its interval is 8)
    src, dst, gi = tree.plan(nv, np.full(4, 3))
    tree.forked(src, dst, gi)
    assert (tree.forked_in == 1).all() and not tree.plan(nv, np.full(4, 3)), "forked in this fight: not again at once"
    print("tree: the interval is by kind of fight, and every fight forks at its first choice (start gap)")

    # a late run: light states, then states with twenty-five relics and a hand-select screen (66 tokens each)
    tc = torch.tensor([18] * 3000 + [66] * 3000, dtype=torch.int64, device=device)
    cut = lambda n, budget: [k for _, k in slices(n, tc, 2048, budget)]  # noqa: E731
    sizes = cut(len(tc), 98304)
    assert sum(sizes) == len(tc) and max(sizes) <= 2048, sizes
    u = 0
    for k in sizes:                                   # never past the budget
        assert k * int(tc[u:u + k].max()) <= 98304, sizes
        u += k
    assert sizes[0] == 2048 and sizes[1] == 98304 // 66, sizes         # light states whole, heavy ones fewer
    assert cut(len(tc), 0) == [min(2048, len(tc) - s) for s in range(0, len(tc), 2048)], "no budget: the micro-batch as given"
    assert [k for _, k in slices(5000, None, 2048, 98304)] == [2048, 2048, 904], "no token counts: the micro-batch as given"
    print(f"micro-batches: {sizes} for 3000 light and 3000 heavy states under a budget of 98,304 samples x tokens")


if __name__ == "__main__":
    selftest()
    print("selftest: OK")
