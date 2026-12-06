"""CUDA-graphed static policy calls for the update: one graph per (batch size, token layout) in one shared memory pool.

The first time a layout comes up it is captured (a second or two); once ``limit`` layouts are captured, a new one falls
back to the smallest captured layout that holds at least as many slots, never to a smaller one (the extra slots are
empty and masked, so the output does not change). Graphs captured this way replay the bf16 kernels (the autocast lives
inside ``StaticPolicy``) and their backward accumulates into the parameters' gradients as usual.
"""
import torch

from agent import StaticPolicy


class GraphedPolicy:
    def __init__(self, agent, amp=True, limit=12):
        self.agent, self.amp, self.limit = agent, amp, limit
        self.pool = torch.cuda.graphs.graph_pool_handle()
        self.graphs = {}
        self.captures = 0

    def __call__(self, obs, mask, keep):
        """(obs [n, OBS_SIZE], mask [n, N_ACTIONS], keep) -> (logits [n, N_ACTIONS], value [n])."""
        key = (obs.shape[0], tuple(keep))
        g = self.graphs.get(key)
        if g is None:
            if len(self.graphs) >= self.limit:
                fits = [k for k in self.graphs if k[0] == key[0] and all(a >= b for a, b in zip(k[1], keep))]
                if fits:
                    return self.graphs[min(fits, key=lambda k: sum(k[1]))](obs, mask)
            g = torch.cuda.make_graphed_callables(StaticPolicy(self.agent, keep, self.amp), (obs, mask), pool=self.pool,
                                                  allow_unused_input=True)   # a layout without choices never runs the
            self.graphs[key] = g                                           # attention head: its parameters just stay at zero
            self.captures += 1
        return g(obs, mask)
