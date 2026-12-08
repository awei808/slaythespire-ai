"""CUDA-graphed static policy calls for the update: one graph per (batch size, token layout).

The first time a layout comes up it is captured (a second or two); once ``limit`` layouts are captured, a new one falls
back to the smallest captured layout that holds at least as many slots, never to a smaller one (the extra slots are
empty and masked, so the output does not change). Graphs captured this way replay the bf16 kernels (the autocast lives
inside ``StaticPolicy``) and their backward accumulates into the parameters' gradients as usual.

Each graph gets its own memory pool. Sharing one pool across graphs that are captured lazily and replayed in an
arbitrary order is unsafe (torch.cuda.graphs warns that a shared pool's graphs must be captured in the order they will
run): replaying an older graph after a newer capture corrupts its captured activations, and the backward then produces
NaNs. Private pools cost memory per layout but keep every replay self-contained.
"""
import torch

from agent import N, StaticPolicy


class GraphedPolicy:
    MAX_KEEP = (N.OBS_LAYOUT["relics"][1], 10, 5, N.OBS_LAYOUT["choices"][1], 5,
                N.OBS_LAYOUT["draw"][1])   # every slot: fits any layout

    def __init__(self, agent, amp=True, limit=4):
        self.agent, self.amp, self.limit = agent, amp, limit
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
                if key[0] != self.MAX_KEEP:
                    # No captured graph is big enough. One graph over every slot fits every later layout, so the pool
                    # stays bounded (the extra slots are empty and masked).
                    key = (key[0], self.MAX_KEEP)
                    g = self.graphs.get(key)
            if g is None:
                g = torch.cuda.make_graphed_callables(StaticPolicy(self.agent, key[1], self.amp), (obs, mask), pool=None,
                                                      allow_unused_input=True)   # a layout without choices never runs
                self.graphs[key] = g                                               # the attention head: its parameters stay zero
            self.captures += 1
        return g(obs, mask)
