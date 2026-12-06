"""Tree rollouts over the slots of one VecEnv: which slots form a group, when a group forks, and which slots hold one state.

The slots form groups of ``k``. When a group is past its interval, and the member about to become its survivor sits on a
state with a real choice (two or more valid actions), the group forks: the survivor, picked at random, is copied into
the other members (``StsVecEnv.fork``: its run whole, RNG state included). The survivors' lines are ordinary on-policy
runs; the other members are branches off them, cut by the group's next fork.

The interval is by what the survivor is doing: out of combat, a normal fight, an elite fight, a boss fight. With
``start_gap`` a fight the group has not forked in yet forks at its first state with a choice, so that no fight goes by
without one.
"""
import numpy as np

OOC, NORMAL, ELITE, BOSS = 0, 1, 2, 3     # what a slot is doing
KINDS = ("ooc", "normal", "elite", "boss")


def context(obs):
    """Per slot: OOC, NORMAL (any fight outside an elite or boss room, event fights included), ELITE or BOSS."""
    g = obs[:, :16]                        # the global block: column 7 is in battle, column 8 the room + 1
    room = g[:, 8]
    return np.where(g[:, 7] > 0, np.select([room == 4, room == 7], [ELITE, BOSS], default=NORMAL), OOC)


class Tree:
    def __init__(self, n, k, every, seed, start_gap=0):
        """every: one interval for everything, or one per kind (out of combat, normal, elite, boss), in steps.
        start_gap > 0: a fight the group has not forked in yet forks at its first state with a choice, no sooner than
        this many steps after the group's last fork."""
        self.every = np.full(4, every, np.int64) if np.isscalar(every) else np.array(every, np.int64)
        if k > 1 and (n % k or (self.every < 2).any() or (start_gap and start_gap < 2)):
            raise ValueError("tree-k must divide the number of envs; every interval and a non-zero start-gap are 2 or more")
        self.n, self.k, self.start_gap = n, k, start_gap
        self.groups = n // k
        self.rng = np.random.default_rng(seed)
        self.alive = np.ones(n, bool)          # on the group's current line (not reset into a run of its own since the fork)
        self.node = np.arange(n, dtype=np.int64)     # one id per state: slots with one id hold one state
        self.fight = np.zeros(n, np.int64)     # fights entered so far
        self.in_battle = np.zeros(n, bool)
        self.forked_in = np.full(self.groups, -1, np.int64)   # the fight each group last forked in (-1: none)
        # out of step, and a tick short of a fork, so that no group forks on the first tick of a rollout
        self.age = self.rng.integers(0, self.every.min() - 1, self.groups) if k > 1 else np.zeros(self.groups, np.int64)

    def plan(self, nvalid, ctx=None):
        """This tick's forks as (src, dst, group) arrays, or None. nvalid: valid actions per slot; ctx: what each is
        doing (``context``; without it the out-of-combat interval serves everywhere)."""
        if self.k == 1:
            return None
        k = self.k
        self.age += 1
        alive, nv = self.alive.reshape(-1, k), nvalid.reshape(-1, k)
        r = self.rng.random(alive.shape)
        r = np.where(alive | ~alive.any(1, keepdims=True), r, -1.0)   # a live member while the line lives, else any
        s = r.argmax(1)
        src = np.arange(len(s)) * k + s                                 # the survivors, if these groups fork
        gap = self.every[ctx[src]] if ctx is not None else self.every[0]
        if self.start_gap:
            fresh = self.fight[src] != self.forked_in                   # in a fight the group has not forked in yet
            gap = np.where(fresh, np.minimum(gap, self.start_gap), gap)
        gi = np.flatnonzero((self.age >= gap) & (nv[np.arange(len(s)), s] >= 2))
        if not len(gi):
            return None
        src = src[gi]
        dst = gi[:, None] * k + np.arange(k)
        return src.repeat(k - 1), dst[dst != src[:, None]], gi

    def forked(self, src, dst, gi):
        """Bookkeeping once env.fork(src, dst) has run."""
        self.node[dst] = self.node[src]
        self.alive[dst] = True
        self.fight[dst] = self.fight[src]
        self.in_battle[dst] = self.in_battle[src]
        self.forked_in[gi] = self.fight[src[::self.k - 1]]     # the survivor of each group (one pair per copied slot)
        self.age[gi] = 0

    def stepped(self, act, ended, in_battle):
        """Bookkeeping after one step (in_battle: the slots' states now). Returns which slots entered a fight."""
        entered = in_battle & ~self.in_battle
        self.fight += entered
        self.in_battle = in_battle & ~ended           # a run that ended is on its next run's first screen
        key = self.node * 256 + act
        key[ended] = -1 - np.flatnonzero(ended)     # a run that ended: the slot is on a new run, a state of its own
        self.node = np.unique(key, return_inverse=True)[1]
        return entered

    def members(self, gi):
        """The slots of these groups, group by group."""
        return (gi[:, None] * self.k + np.arange(self.k)).ravel()
