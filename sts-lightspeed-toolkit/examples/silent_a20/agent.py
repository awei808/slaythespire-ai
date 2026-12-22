"""The example model: a PPO agent with learned embeddings for the id columns of the observation.

Each id indexes an embedding table instead, and
the rest of a row stays a normalised number. Cards, relics, potions and monsters are shared across every block they
appear in, so a card learned in the hand is the same vector in the deck or on a reward screen.

A card is what its text says (N.CARD_FACTS: damage, block, draw, Weak, ... per upgrade level, fixed) plus a small learned
vector for whatever the facts miss, so training goes to using cards and not to finding out what they do. Relics and
potions are built the same way (N.RELIC_FACTS: tier, when it fires, what it does; N.POTION_FACTS).

Deck, discard, exhaust and relics are sums over a row encoder: their order carries little, and the sum keeps the count.
The draw pile is an unordered set too, but it is the policy's future hand, so it keeps one token per card (no position)
instead of a pool. That encoder runs once per forward over the table (every card, upgraded or not) instead of over each
of the 288 pile rows, then rows look up the result. Hand, monsters and choices stay in place because actions index them;
choices and map are projected down before the trunk, which keeps its input small. The observation itself does not
change. Relic counters are a second sum over the relic rows, each weighted by the number shown on the relic.

With hand_set the hand is a set: where a card sits matters only to the action that plays it. The trunk sees a sum over
the hand rows, and PlayHead scores each playable card and target with one network, so what is learned about a card holds
in every slot and the same hand in another order gives the same choice.

With choice_set the same holds for offered cards (reward, shop, card select): they reach the trunk as a sum, and only
DeckAttention scores them. Other choices keep their slots, where the slot carries meaning.

With potion_set the held potions are a set as well, and PotionHead scores using or discarding each one.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from sts_rl import N_ACTIONS, OBS_SIZE
from sts_rl.obs import N

L = N.OBS_LAYOUT
CARD_VEC, RELIC_VEC, POTION_VEC, MONSTER = 8, 8, 8, 16
CHOICES_OUT, MAP_OUT = 256, 64
ACT_CHOICE = 81   # choice i of the screen is action 81 + i
G_IN_BATTLE = 7   # global block column
ACT_POTION, N_TARGETS = 50, 5   # play actions: hand slot * N_TARGETS + target
ACT_DISCARD, ACT_END_TURN = 75, 80   # potion actions: ACT_POTION + slot * N_TARGETS + target; ACT_DISCARD + slot
POTION_SET_ROW = 32
G_HAND_TARGET = 4   # hand row: needs a target
HAND_SET_ROW = 64
PILES = ("deck", "draw", "discard", "exhaust")
K_CARD, K_RELIC, K_POTION, K_MATCH = (N.CHOICE_KINDS.index(k) for k in ("CARD", "RELIC", "POTION", "MATCH_CARD"))
G_SCREEN, G_BATTLE, G_ROOM, G_EVENT, G_BOSS, G_POTIONS, G_TASK = 6, 7, 8, 9, 15, 17, 26
N_POTION_SLOTS = 5
# g[26] is a CardSelectTask in battle and a select screen type outside it: one table, offset by the battle flag
TASK_OFFSET = 32
NIGHTMARES = [N.CLASS_RETAIN + 10 + 1 + 3 * k for k in range(4)]   # CLASS_SILENT + 1 + 3k: a Nightmare copy's card id
ORB_TYPES = [N.CLASS_ORBS + N.ORB_W * o for o in range(N.MAX_ORBS)]


CHOICES_OFF, CHOICES_ROWS, CHOICES_W = L["choices"]


class RunningNorm(nn.Module):
    """Observation normalisation with running mean / var (updated from rollouts only)."""

    def __init__(self, size):
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("var", torch.ones(size))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        var = (self.var * self.count + bv * bc + d * d * self.count * bc / tot) / tot
        self.mean += d * bc / tot
        self.var.copy_(var)          # in place: a captured CUDA graph holds on to the buffer's address
        self.count.fill_(tot)

    def forward(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + 1e-6)).clamp(-10, 10)


def no_unpick(o, m):
    """On a many-card select in battle, picking a chosen card again un-picks it. That is a loop with no end and no cost, and
    a policy learned to stay in it instead of losing a fight, until max_steps. Any set of picks can still be made in one
    pass, so a chosen card leaves the mask. The env column 3 of a card choice in battle is its picked flag."""
    c = o[:, CHOICES_OFF:CHOICES_OFF + CHOICES_ROWS * CHOICES_W].view(-1, CHOICES_ROWS, CHOICES_W)
    picked = (o[:, G_IN_BATTLE, None] > 0) & (c[..., 0] == K_CARD) & (c[..., 3] > 0)
    m[:, ACT_CHOICE:ACT_CHOICE + CHOICES_ROWS] &= ~picked
    return m


def card_facts(extra=None):
    """[2 * (ids + 1), facts]: index id + (ids + 1) * upgraded with id 0 = no card; each column scaled to at most 1.

    ``extra``: a .npy of shape (2, cards, columns) from card_facts_extra.py, appended to the native table."""
    f = np.asarray(N.CARD_FACTS, dtype=np.float32)
    if extra:
        from card_facts_extra import load
        f = np.concatenate([f, load(extra)], 2)
    f = np.concatenate([np.zeros((2, 1, f.shape[2]), np.float32), f], 1).reshape(-1, f.shape[2])
    return torch.from_numpy(f / np.maximum(np.abs(f).max(0), 1))


def item_facts(table, names):
    """[ids + 1, facts]: index by id with 0 = none; each column scaled to at most 1."""
    f = np.asarray(table, dtype=np.float32)
    assert len(f) == len(names)
    f = np.concatenate([np.zeros((1, f.shape[1]), np.float32), f])
    return torch.from_numpy(f / np.maximum(np.abs(f).max(0), 1))


def block(x, name):
    off, rows, width = L[name]
    return x[:, off:off + rows * width].view(-1, rows, width)


def pool(table, idx, valid):
    """Sum of the table rows the occupied slots name, per observation: counts times table (indexing the table is the
    slowest step of backward by far)."""
    counts = table.new_zeros(valid.shape[0], table.shape[0]).scatter_add_(1, idx, valid.to(table.dtype))
    return counts @ table / 10


def mlp(n_in, n_out):
    return nn.Sequential(nn.Linear(n_in, n_out), nn.ReLU())


def token_keep(o):
    """For a batch of observations ([batch, OBS_SIZE]): the slots each variable token group needs, as (relics, hand,
    monsters, choices, potions). A group's filled slots are a prefix, so one past the last slot filled anywhere in the
    batch holds them all; TokenTransformer drops the rest, which changes nothing but the cost."""
    o = o.detach().cpu().numpy() if torch.is_tensor(o) else np.asarray(o)

    def need(rows):   # one past the last slot any observation of the batch fills
        filled = np.flatnonzero((rows > 0).any(0))
        return int(filled[-1]) + 1 if len(filled) else 0

    def ids(name, rows):
        off, _, width = L[name]
        return o[:, off:off + rows * width].reshape(-1, rows, width)[..., 0]

    # Every slot of the block is counted: a screen can fill more than 16 choices (card selects of a whole deck), and
    # the old cap of 16 silently dropped the tail in the static path while the eager path read it.
    return (need(ids("relics", L["relics"][1])), need(ids("hand", 10)), need(ids("monsters", 5)),
            need(ids("choices", L["choices"][1])), need(o[:, G_POTIONS:G_POTIONS + N_POTION_SLOTS]),
            need(ids("draw", L["draw"][1])))


KEEP_LADDER = ((0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40), (0, 5, 10), (0, 5),
               (0, 4, 8, 12, 16, 20, 24, 32, 48, 64), (0, 3, 5),
               (0, 8, 16, 24, 32, 40, 48, 56, 64))


def quantize(keep):
    """A batch's token counts rounded up the ladder. Fewer distinct layouts, which lets one CUDA graph serve many
    batches; the extra slots are empty and masked, so nothing changes but the cost."""
    return tuple(min(v for v in ladder if v >= x) if x <= ladder[-1] else ladder[-1] for x, ladder in zip(keep, KEEP_LADDER))


class ObsEncoder(nn.Module):
    def __init__(self, card_vec=CARD_VEC, hand_set=False, choice_set=False, potion_set=False, card_extra=None):
        super().__init__()
        self.hand_set, self.choice_set, self.potion_set = hand_set, choice_set, potion_set
        self.card = nn.Embedding(len(N.CARD_NAMES) + 1, card_vec, padding_idx=0)
        self.register_buffer("facts", card_facts(card_extra))
        CARD = self.facts.shape[1] + card_vec
        self.relic = nn.Embedding(len(N.RELIC_NAMES) + 1, RELIC_VEC, padding_idx=0)
        self.potion = nn.Embedding(len(N.POTION_NAMES) + 1, POTION_VEC, padding_idx=0)
        self.register_buffer("relic_facts", item_facts(N.RELIC_FACTS, N.RELIC_NAMES))
        self.register_buffer("potion_facts", item_facts(N.POTION_FACTS, N.POTION_NAMES))
        RELIC = self.relic_facts.shape[1] + RELIC_VEC
        POTION = self.potion_facts.shape[1] + POTION_VEC
        self.monster = nn.Embedding(len(N.MONSTER_NAMES) + 1, MONSTER, padding_idx=0)
        self.intent = nn.Embedding(len(N.INTENT_NAMES) + 1, 8, padding_idx=0)
        self.room = nn.Embedding(len(N.ROOM_NAMES) + 1, 4, padding_idx=0)
        self.event = nn.Embedding(len(N.EVENT_NAMES) + 1, 8, padding_idx=0)
        self.boss = nn.Embedding(len(N.ENCOUNTER_NAMES) + 1, 8, padding_idx=0)
        self.screen = nn.Embedding(len(N.SCREEN_NAMES), 4)
        self.task = nn.Embedding(2 * TASK_OFFSET, 8)
        self.kind = nn.Embedding(len(N.CHOICE_KINDS), 4)
        self.character = nn.Embedding(len(N.CHARACTERS) + 1, 4, padding_idx=0)
        self.stance = nn.Embedding(len(N.STANCE_NAMES), 4)
        self.orb = nn.Embedding(len(N.ORB_NAMES) + 1, 4, padding_idx=0)

        self.pile_row = mlp(CARD + 1, 64)
        self.relic_row = mlp(RELIC, 32)
        self.potion_row = mlp(POTION, POTION_SET_ROW) if potion_set else None
        hand_w, mons_w, choice_w = L["hand"][2], L["monsters"][2], L["choices"][2]
        self.hand_row = mlp(CARD + hand_w - 1 + hand_set, HAND_SET_ROW if hand_set else 32)   # with hand_set: + retained
        self.monster_row = mlp(MONSTER + 8 + mons_w - 2, 64)
        # kind, the id as whichever table its kind names, and the numbers (also column 1, which holds no id for most kinds)
        self.choice_row = mlp(4 + CARD + RELIC + POTION + choice_w - 1, 16)
        self.choices_proj = mlp(L["choices"][1] * 16, CHOICES_OUT)
        self.map_proj = mlp(L["map"][1] * (4 + L["map"][2] - 1), MAP_OUT)

        drop = {G_SCREEN, G_ROOM, G_EVENT, G_BOSS, G_TASK, *range(G_POTIONS, G_POTIONS + N_POTION_SLOTS)}
        self.global_num = [i for i in range(L["global"][2]) if i not in drop]
        drop = {0, 1, *ORB_TYPES, *NIGHTMARES, *(i + 1 for i in NIGHTMARES)}
        if hand_set:   # per hand slot: goes with the card instead
            drop |= set(range(N.CLASS_RETAIN, N.CLASS_RETAIN + L["hand"][1]))
        self.class_num = [i for i in range(L["class"][2]) if i not in drop]
        # the same lists as tensors, for the static path: indexing with a CPU list copies it to the device, which a
        # capturing stream does not allow (not in the state dict: checkpoints stay as they were)
        for name, idx in (("global_idx", self.global_num), ("class_idx", self.class_num),
                          ("orb_idx", ORB_TYPES), ("nightmare_idx", NIGHTMARES),
                          ("nightmare_up_idx", [i + 1 for i in NIGHTMARES])):
            self.register_buffer(name, torch.tensor(idx, dtype=torch.long), persistent=False)
        self.out_size = (
            len(PILES) * 64 + 32 + 32 + MAP_OUT
            + CHOICES_OUT + (16 if choice_set else 0) + (HAND_SET_ROW if hand_set else L["hand"][1] * 32) + L["monsters"][1] * 64
            + len(self.global_num) + 4 + 4 + 8 + 8 + 8 + (POTION_SET_ROW if potion_set else N_POTION_SLOTS * POTION)
            + L["player"][2] + len(self.class_num) + 4 + 4 + N.MAX_ORBS * 4 + len(NIGHTMARES) * CARD
        )

    def cards(self, i, up):
        return torch.cat([self.facts[i + self.card.num_embeddings * up.clamp(max=1)], self.card(i)], -1)

    def choice_rows(self, raw, z):
        """[batch, choice slots, choice_row width]: the same row features the action head scores for every choice."""
        ids = lambda x: x.long()  # noqa: E731
        r, q = block(raw, "choices"), block(z, "choices")
        b, c = (r[..., 0] > 0).nonzero(as_tuple=True)
        kind, a0 = ids(r[b, c, 0]), ids(r[b, c, 1])
        is_card = (kind == K_CARD) | (kind == K_MATCH)
        card = self.cards(a0 * is_card, ids(r[b, c, 2]).clamp(min=0) * is_card)
        relic = self.relics(a0 * (kind == K_RELIC))
        potion = self.potions(a0 * (kind == K_POTION))
        row = self.choice_row(torch.cat([self.kind(kind), card, relic, potion, q[b, c, 1:]], -1))
        out = row.new_zeros(r.shape[0], r.shape[1], row.shape[-1])
        out[b, c] = row
        return out

    def relics(self, i):
        return torch.cat([self.relic_facts[i], self.relic(i)], -1)

    def potions(self, i):
        return torch.cat([self.potion_facts[i], self.potion(i)], -1)

    def potion_rows(self, raw):
        """[batch, potion slots, POTION_SET_ROW], with potion_set."""
        return self.potion_row(self.potions(block(raw, "global")[:, 0, G_POTIONS:G_POTIONS + N_POTION_SLOTS].long()))

    def hand_rows(self, raw, z):
        """[batch, hand slots, HAND_SET_ROW], with hand_set."""
        r, q = block(raw, "hand"), block(z, "hand")
        retain = block(raw, "class")[:, 0, N.CLASS_RETAIN:N.CLASS_RETAIN + r.shape[1]].unsqueeze(-1)
        return self.hand_row(torch.cat([self.cards(r[..., 0].long(), r[..., 1].long()), q[..., 1:], retain], -1))

    def monster_rows(self, raw, z):
        r, q = block(raw, "monsters"), block(z, "monsters")
        return self.monster_row(torch.cat([self.monster(r[..., 0].long()), self.intent(r[..., 7].long()),
                                           q[..., 1:7], q[..., 8:]], -1))

    def forward(self, raw, z):
        """raw: the observation (ids are read from it); z: the same observation normalised."""
        ids = lambda x: x.long()  # noqa: E731
        out = []
        w = self.card.weight
        n = w.shape[0]
        table = self.pile_row(torch.cat([self.facts, torch.cat([w, w]),
                                         torch.arange(2 * n, device=w.device).ge(n).float().unsqueeze(-1)], -1))
        for name in PILES:
            r = block(raw, name)
            out.append(pool(table, ids(r[..., 0]) + n * ids(r[..., 1]).clamp(max=1), r[..., 0] > 0))

        r = block(raw, "relics")
        relics = self.relic_row(torch.cat([self.relic_facts, self.relic.weight], -1))
        out.append(pool(relics, ids(r[..., 0]), r[..., 0] > 0))
        out.append(pool(relics, ids(r[..., 0]), r[..., 1]))

        r, q = block(raw, "map"), block(z, "map")
        out.append(self.map_proj(torch.cat([self.room(ids(r[..., 0])), q[..., 1:]], -1).flatten(1)))

        r, q = block(raw, "choices"), block(z, "choices")
        b, c = (r[..., 0] > 0).nonzero(as_tuple=True)   # a screen fills few of the 64 slots: encode only those
        kind, a0 = ids(r[b, c, 0]), ids(r[b, c, 1])
        is_card = (kind == K_CARD) | (kind == K_MATCH)
        card = self.cards(a0 * is_card, ids(r[b, c, 2]).clamp(min=0) * is_card)
        relic = self.relics(a0 * (kind == K_RELIC))
        potion = self.potions(a0 * (kind == K_POTION))
        row = self.choice_row(torch.cat([self.kind(kind), card, relic, potion, q[b, c, 1:]], -1))
        if self.choice_set:
            offered = is_card.to(row.dtype).unsqueeze(-1)
            out.append(row.new_zeros(r.shape[0], row.shape[-1]).index_add(0, b, row * offered) / 4)
            row = row * (1 - offered)
        slots = row.new_zeros(r.shape[0] * r.shape[1], row.shape[-1]).index_add(0, b * r.shape[1] + c, row)
        out.append(self.choices_proj(slots.view(r.shape[0], -1)))

        r, q = block(raw, "hand"), block(z, "hand")
        if self.hand_set:
            out.append((self.hand_rows(raw, z) * (r[..., :1] > 0)).sum(1) / 10)
        else:
            out.append(self.hand_row(torch.cat([self.cards(ids(r[..., 0]), ids(r[..., 1])), q[..., 1:]], -1)).flatten(1))

        out.append(self.monster_rows(raw, z).flatten(1))

        g, q = block(raw, "global")[:, 0], block(z, "global")[:, 0]
        task = ids(g[:, G_TASK]) + TASK_OFFSET * ids(g[:, G_BATTLE])
        out += [q.index_select(1, self.global_idx), self.screen(ids(g[:, G_SCREEN])), self.room(ids(g[:, G_ROOM])),
                self.event(ids(g[:, G_EVENT])), self.boss(ids(g[:, G_BOSS])), self.task(task),
                ((self.potion_rows(raw) * (g[:, G_POTIONS:G_POTIONS + N_POTION_SLOTS] > 0).unsqueeze(-1)).sum(1) / N_POTION_SLOTS
                 if self.potion_set else self.potions(ids(g[:, G_POTIONS:G_POTIONS + N_POTION_SLOTS])).flatten(1))]

        out.append(block(z, "player")[:, 0])

        c, q = block(raw, "class")[:, 0], block(z, "class")[:, 0]
        out += [q.index_select(1, self.class_idx), self.character(ids(c[:, 0])), self.stance(ids(c[:, 1])),
                self.orb(c.index_select(1, self.orb_idx).long()).flatten(1),
                self.cards(c.index_select(1, self.nightmare_idx).long(), c.index_select(1, self.nightmare_up_idx).long()).flatten(1)]
        return torch.cat(out, -1)

    def forward_static(self, raw, z, keep):
        """The same vector as ``forward`` with the slots the batch does not need cut and no data-dependent shape: what
        ``forward`` gathers with ``nonzero`` (the filled choice slots) is built whole here and masked, so a call can be
        captured as a CUDA graph."""
        ids = lambda x: x.long()  # noqa: E731
        out = []
        w = self.card.weight
        n = w.shape[0]
        table = self.pile_row(torch.cat([self.facts, torch.cat([w, w]),
                                         torch.arange(2 * n, device=w.device).ge(n).float().unsqueeze(-1)], -1))
        for name in PILES:
            r = block(raw, name)
            out.append(pool(table, ids(r[..., 0]) + n * ids(r[..., 1]).clamp(max=1), r[..., 0] > 0))

        r = block(raw, "relics")
        relics = self.relic_row(torch.cat([self.relic_facts, self.relic.weight], -1))
        out.append(pool(relics, ids(r[..., 0]), r[..., 0] > 0))
        out.append(pool(relics, ids(r[..., 0]), r[..., 1]))

        r, q = block(raw, "map"), block(z, "map")
        out.append(self.map_proj(torch.cat([self.room(ids(r[..., 0])), q[..., 1:]], -1).flatten(1)))

        r, q = block(raw, "choices")[:, :keep[3]], block(z, "choices")[:, :keep[3]]
        valid = r[..., 0] > 0
        kind, a0 = ids(r[..., 0]), ids(r[..., 1])
        is_card = ((kind == K_CARD) | (kind == K_MATCH)) & valid
        card = self.cards(a0 * is_card, ids(r[..., 2]).clamp(min=0) * is_card)
        relic = self.relics(a0 * ((kind == K_RELIC) & valid))
        potion = self.potions(a0 * ((kind == K_POTION) & valid))
        row = self.choice_row(torch.cat([self.kind(kind), card, relic, potion, q[..., 1:]], -1)) * valid.unsqueeze(-1)
        if self.choice_set:
            offered = is_card.to(row.dtype).unsqueeze(-1)
            out.append((row * offered).sum(1) / 4)
            row = row * (1 - offered)
        slots = row.new_zeros(r.shape[0], CHOICES_ROWS, row.shape[-1])
        slots[:, :r.shape[1]] = row
        out.append(self.choices_proj(slots.flatten(1)))

        r, q = block(raw, "hand"), block(z, "hand")
        if self.hand_set:
            out.append((self.hand_rows(raw, z) * (r[..., :1] > 0)).sum(1) / 10)
        else:
            out.append(self.hand_row(torch.cat([self.cards(ids(r[..., 0]), ids(r[..., 1])), q[..., 1:]], -1)).flatten(1))

        out.append(self.monster_rows(raw, z).flatten(1))

        g, q = block(raw, "global")[:, 0], block(z, "global")[:, 0]
        task = ids(g[:, G_TASK]) + TASK_OFFSET * ids(g[:, G_BATTLE])
        out += [q.index_select(1, self.global_idx), self.screen(ids(g[:, G_SCREEN])), self.room(ids(g[:, G_ROOM])),
                self.event(ids(g[:, G_EVENT])), self.boss(ids(g[:, G_BOSS])), self.task(task),
                ((self.potion_rows(raw) * (g[:, G_POTIONS:G_POTIONS + N_POTION_SLOTS] > 0).unsqueeze(-1)).sum(1) / N_POTION_SLOTS
                 if self.potion_set else self.potions(ids(g[:, G_POTIONS:G_POTIONS + N_POTION_SLOTS])).flatten(1))]

        out.append(block(z, "player")[:, 0])

        c, q = block(raw, "class")[:, 0], block(z, "class")[:, 0]
        out += [q.index_select(1, self.class_idx), self.character(ids(c[:, 0])), self.stance(ids(c[:, 1])),
                self.orb(c.index_select(1, self.orb_idx).long()).flatten(1),
                self.cards(c.index_select(1, self.nightmare_idx).long(), c.index_select(1, self.nightmare_up_idx).long()).flatten(1)]
        return torch.cat(out, -1)


class DeckAttention(nn.Module):
    """Scores each offered card against the master deck, added to that choice's logit: the offered card asks, every deck
    card answers by how much it matters to it. The same weights serve every slot and every card, so a synergy learned once
    holds anywhere its cards appear. Attention uses a sigmoid per deck card, not a softmax, so that five relevant cards count
    for more than one. The last layer starts at zero, so a fresh head changes nothing until it learns."""

    def __init__(self, card_size, ctx_size, heads=4, d=16, ctx_out=32, numbers=0):
        super().__init__()
        self.heads, self.d, self.numbers = heads, d, numbers
        self.query, self.key, self.val = (nn.Linear(card_size, heads * d) for _ in range(3))
        self.ctx = mlp(ctx_size, ctx_out)
        self.score = nn.Sequential(nn.Linear(card_size + heads * d + ctx_out + numbers, 128 + 128 * bool(numbers)), nn.ReLU(),
                                   nn.Linear(128 + 128 * bool(numbers), 1))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, enc, raw, e):
        """Returns [batch, N_ACTIONS] to add to the logits."""
        r = block(raw, "choices")
        b, c = (r[..., 0] == K_CARD).nonzero(as_tuple=True)
        if len(b) == 0:
            return e.new_zeros(raw.shape[0], N_ACTIONS)
        n = enc.card.num_embeddings
        w = enc.card.weight
        table = torch.cat([enc.facts, torch.cat([w, w])], -1)
        # index_select and index_add throughout: the backward of x[idx] is by far the slowest step here
        offered = table.index_select(0, r[b, c, 1].long() + n * r[b, c, 2].long().clamp(0, 1))
        deck = block(raw, "deck")[b]
        rows = (deck[..., 0].long() + n * deck[..., 1].long().clamp(max=1)).flatten()
        q = self.query(offered).view(-1, self.heads, self.d)                     # [n, heads, d]
        k = self.key(table).index_select(0, rows).view(-1, deck.shape[1], self.heads, self.d)   # [n, deck, heads, d]
        v = self.val(table).index_select(0, rows).view(-1, deck.shape[1], self.heads, self.d)
        weight = torch.sigmoid((k * q.unsqueeze(1)).sum(-1) / self.d ** 0.5) * (deck[..., 0] > 0).unsqueeze(-1).to(q.dtype)
        out = (weight.unsqueeze(-1) * v).sum(1) / 10                             # [n, heads, d]
        parts = [offered, out.flatten(1), self.ctx(e).index_select(0, b)]
        if self.numbers:   # price or reward group, or in battle picked (0 or 1, so not scaled); and column 4
            third = r[b, c, 3] / torch.where(raw[b, G_IN_BATTLE] > 0, 1.0, 100.0)
            parts.append(torch.stack([third, r[b, c, 4]], -1))
        s = self.score(torch.cat(parts, -1)).squeeze(-1)
        out = torch.zeros(raw.shape[0] * N_ACTIONS, dtype=torch.float32, device=e.device)
        return out.index_add(0, b * N_ACTIONS + ACT_CHOICE + c, s.float()).view(-1, N_ACTIONS)

    def forward_static(self, enc, raw, body, keep_c):
        """The same logits for every choice slot of the batch at once (zero where the slot holds no card): no
        ``nonzero``, so a call can be captured as a CUDA graph."""
        out = torch.zeros(raw.shape[0], N_ACTIONS, dtype=torch.float32, device=raw.device)
        if keep_c == 0:
            return out
        r = block(raw, "choices")[:, :keep_c]
        valid = r[..., 0] > 0
        n = enc.card.num_embeddings
        w = enc.card.weight
        table = torch.cat([enc.facts, torch.cat([w, w])], -1)
        offered = table.index_select(0, (r[..., 1].long() + n * r[..., 2].long().clamp(0, 1)).flatten()).view(-1, keep_c, table.shape[-1])
        deck = block(raw, "deck")
        rows = (deck[..., 0].long() + n * deck[..., 1].long().clamp(max=1)).flatten()
        q = self.query(offered).view(-1, keep_c, self.heads, self.d)
        k = self.key(table).index_select(0, rows).view(-1, deck.shape[1], self.heads, self.d)
        v = self.val(table).index_select(0, rows).view(-1, deck.shape[1], self.heads, self.d)
        weight = torch.sigmoid((k.unsqueeze(1) * q.unsqueeze(2)).sum(-1) / self.d ** 0.5) \
            * (deck[..., 0] > 0).unsqueeze(1).unsqueeze(-1).to(q.dtype)
        got = (weight.unsqueeze(-1) * v.unsqueeze(1)).sum(2) / 10               # [batch, keep_c, heads, d]
        parts = [offered, got.flatten(2), self.ctx(body).unsqueeze(1).expand(-1, keep_c, -1)]
        if self.numbers:   # price or reward group, or in battle picked (0 or 1, so not scaled); and column 4
            third = r[..., 3] / torch.where(raw[:, G_IN_BATTLE] > 0, 1.0, 100.0).unsqueeze(-1)
            parts.append(torch.stack([third, r[..., 4]], -1))
        s = self.score(torch.cat(parts, -1)).squeeze(-1) * (r[..., 0] == K_CARD).to(offered.dtype)
        out[:, ACT_CHOICE:ACT_CHOICE + keep_c] = s.float()
        return out


class PlayHead(nn.Module):
    """Logits of the play actions (hand slot x target): one network over a card, its target and the situation. Only
    the valid actions are scored. An untargeted card has one action, and its target row is zeroed."""

    def __init__(self, body_size):
        super().__init__()
        self.ctx = mlp(body_size, 128)
        self.score = nn.Sequential(nn.Linear(HAND_SET_ROW + 64 + 128 + N.ACTION_W, 256), nn.ReLU(), nn.Linear(256, 1))
        nn.init.orthogonal_(self.score[-1].weight, 0.01)
        nn.init.zeros_(self.score[-1].bias)
        with torch.no_grad():   # action facts start neutral; the first updates learn how much to trust them
            self.score[0].weight[:, -N.ACTION_W:] = 0

    def forward(self, enc, raw, z, body, mask):
        """Returns [batch, N_ACTIONS], zero outside the play actions."""
        b, a = mask[:, :ACT_POTION].nonzero(as_tuple=True)
        if len(b) == 0:
            return body.new_zeros(raw.shape[0], N_ACTIONS)
        hand, mons = enc.hand_rows(raw, z), enc.monster_rows(raw, z)
        h, t = a // N_TARGETS, a % N_TARGETS
        card = hand.view(-1, hand.shape[-1]).index_select(0, b * hand.shape[1] + h)
        mon = mons.view(-1, mons.shape[-1]).index_select(0, b * mons.shape[1] + t)
        targeted = block(raw, "hand")[..., G_HAND_TARGET].reshape(-1).index_select(0, b * hand.shape[1] + h)
        action = block(z, "action").reshape(-1, N.ACTION_W).index_select(
            0, (b * 10 + h) * N.ACTION_TARGETS + t)
        s = self.score(torch.cat([card, mon * targeted.unsqueeze(-1), self.ctx(body).index_select(0, b),
                                  action], -1)).squeeze(-1)
        out = torch.zeros(raw.shape[0] * N_ACTIONS, dtype=torch.float32, device=body.device)
        return out.index_add(0, b * N_ACTIONS + a, s.float()).view(-1, N_ACTIONS)

    def forward_static(self, enc, raw, z, body):
        """All (hand slot, target) pairs scored; the caller masks the invalid ones. No ``nonzero``, no data-dependent
        shape: a call can be captured as a CUDA graph."""
        hand, mons = enc.hand_rows(raw, z), enc.monster_rows(raw, z)
        card = hand.unsqueeze(2).expand(-1, -1, N_TARGETS, -1)                       # [batch, 10, 5, HAND_SET_ROW]
        mon = mons.unsqueeze(1).expand(-1, hand.shape[1], -1, -1)                    # [batch, 10, 5, 64]
        targeted = block(raw, "hand")[..., G_HAND_TARGET].unsqueeze(-1)             # [batch, 10, 1]
        ctx = self.ctx(body).unsqueeze(1).unsqueeze(1).expand(-1, hand.shape[1], N_TARGETS, -1)
        action = block(z, "action").reshape(raw.shape[0], 10, N_TARGETS, N.ACTION_W)
        s = self.score(torch.cat([card, mon * targeted.unsqueeze(-1), ctx, action], -1)).squeeze(-1)
        out = torch.zeros(raw.shape[0], N_ACTIONS, dtype=torch.float32, device=body.device)
        out[:, :ACT_POTION] = s.reshape(raw.shape[0], -1).float()
        return out


class PotionHead(nn.Module):
    """Logits of using and discarding a held potion: one network over the potion, its target and the situation, with a
    flag for discarding. Only the valid actions are scored. Without a target the target row is zeroed."""

    def __init__(self, body_size):
        super().__init__()
        self.ctx = mlp(body_size, 64)
        self.score = nn.Sequential(nn.Linear(POTION_SET_ROW + 64 + 64 + 1, 128), nn.ReLU(), nn.Linear(128, 1))
        nn.init.orthogonal_(self.score[-1].weight, 0.01)
        nn.init.zeros_(self.score[-1].bias)
        self.targeted = N.POTION_FACT_NAMES.index("targeted")

    def forward(self, enc, raw, z, body, mask):
        """Returns [batch, N_ACTIONS], zero outside the potion actions."""
        b, a = mask[:, ACT_POTION:ACT_END_TURN].nonzero(as_tuple=True)
        if len(b) == 0:
            return body.new_zeros(raw.shape[0], N_ACTIONS)
        a = a + ACT_POTION
        discard = a >= ACT_DISCARD
        s = torch.where(discard, a - ACT_DISCARD, (a - ACT_POTION) // N_TARGETS)
        t = torch.where(discard, torch.zeros_like(a), (a - ACT_POTION) % N_TARGETS)
        pots, mons = enc.potion_rows(raw), enc.monster_rows(raw, z)
        pot = pots.view(-1, pots.shape[-1]).index_select(0, b * pots.shape[1] + s)
        mon = mons.view(-1, mons.shape[-1]).index_select(0, b * mons.shape[1] + t)
        ids = block(raw, "global")[:, 0, G_POTIONS:G_POTIONS + N_POTION_SLOTS].long().view(-1).index_select(0, b * pots.shape[1] + s)
        aimed = (enc.potion_facts[ids, self.targeted] > 0) & ~discard
        flag = discard.to(pot.dtype).unsqueeze(-1)
        x = torch.cat([pot, mon * aimed.to(pot.dtype).unsqueeze(-1), self.ctx(body).index_select(0, b), flag], -1)
        out = torch.zeros(raw.shape[0] * N_ACTIONS, dtype=torch.float32, device=body.device)
        return out.index_add(0, b * N_ACTIONS + a, self.score(x).squeeze(-1).float()).view(-1, N_ACTIONS)

    def forward_static(self, enc, raw, z, body):
        """Every potion action scored (each potion on each target, and each discard); the caller masks the invalid
        ones. No ``nonzero``, no data-dependent shape: a call can be captured as a CUDA graph."""
        pots, mons = enc.potion_rows(raw), enc.monster_rows(raw, z)                  # [batch, 5, 32], [batch, 5, 64]
        ids = block(raw, "global")[:, 0, G_POTIONS:G_POTIONS + N_POTION_SLOTS].long()
        aimed = (enc.potion_facts[ids, self.targeted] > 0).unsqueeze(-1).unsqueeze(-1)
        mon = mons.unsqueeze(1).expand(-1, pots.shape[1], -1, -1)
        ctx = self.ctx(body).unsqueeze(1).unsqueeze(1).expand(-1, pots.shape[1], N_TARGETS, -1)
        drink = torch.cat([pots.unsqueeze(2).expand(-1, -1, N_TARGETS, -1), mon * aimed.to(pots.dtype), ctx,
                           pots.new_zeros(raw.shape[0], pots.shape[1], N_TARGETS, 1)], -1)
        disc = torch.cat([pots, pots.new_zeros(raw.shape[0], pots.shape[1], mons.shape[-1]),
                          self.ctx(body).unsqueeze(1).expand(-1, pots.shape[1], -1),
                          pots.new_ones(raw.shape[0], pots.shape[1], 1)], -1)
        out = torch.zeros(raw.shape[0], N_ACTIONS, dtype=torch.float32, device=body.device)
        out[:, ACT_POTION:ACT_DISCARD] = self.score(drink).squeeze(-1).reshape(raw.shape[0], -1).float()
        out[:, ACT_DISCARD:ACT_END_TURN] = self.score(disc).squeeze(-1).float()
        return out


class TokenTransformer(nn.Module):
    """4-layer pre-norm Transformer over entity tokens.

    Tokens: CLS, global, 3 pooled piles (deck/discard/exhaust), one token per draw-pile card, 40 relics, 10 hand cards,
    5 monsters, 64 choices, 5 potions and one flat-observation token. Each group gets a learned type embedding; empty
    slots are masked out. The draw-pile tokens carry no position: the pile is a set, so a permutation is the same state.
    The CLS output is the trunk vector used by the policy and value heads.
    """

    GROUPS = ("cls", "global", "pile", "draw", "relic", "hand", "monster", "choice", "potion", "flat")
    MAX_RELICS, MAX_CHOICES, MAX_DRAW = 40, 64, 64

    def __init__(self, enc, d_model=256, n_layers=4, n_heads=4, ff_mult=4, dropout=0.0):
        super().__init__()
        assert enc.hand_set and enc.potion_set, "TokenTransformer expects hand_set and potion_set"
        self.d_model = d_model
        self.enc = enc
        card_size = enc.facts.shape[1] + enc.card.weight.shape[1]
        relic_size = enc.relic_facts.shape[1] + enc.relic.weight.shape[1]
        potion_size = enc.potion_facts.shape[1] + enc.potion.weight.shape[1]
        self.global_proj = nn.Linear(len(enc.global_num) + 4 + 4 + 8 + 8 + 8, d_model)
        self.pile_proj = nn.Linear(64, d_model)     # deck / discard / exhaust: one pooled token each
        self.draw_proj = nn.Linear(64, d_model)     # draw pile: one token per card, no position (it is a set)
        self.relic_proj = nn.Linear(relic_size, d_model)
        self.hand_proj = nn.Linear(HAND_SET_ROW, d_model)
        self.monster_proj = nn.Linear(64, d_model)
        self.choice_proj = nn.Linear(16, d_model)
        self.potion_proj = nn.Linear(POTION_SET_ROW, d_model)
        self.flat_proj = nn.Linear(enc.out_size, d_model)
        self.type_emb = nn.Embedding(len(self.GROUPS), d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * ff_mult,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, e, raw, z, enc=None, keep=None):
        """keep: the slots each variable group needs in this batch, from ``token_keep`` (None: all of them). An empty slot
        is masked out of the attention and its output is never read, so the slots past the longest filled one of the
        batch are left out: the same output for less work."""
        enc = enc or self.enc
        ids = lambda x: x.long()  # noqa: E731
        b = raw.shape[0]
        keep = keep or (self.MAX_RELICS, 10, 5, self.MAX_CHOICES, N_POTION_SLOTS, self.MAX_DRAW)
        tokens, pads, types = [], [], []

        def add(t, group, valid):
            tokens.append(t)
            pads.append(~valid)
            types.append(torch.full(valid.shape, self.GROUPS.index(group), device=raw.device))

        one = torch.ones(b, 1, dtype=torch.bool, device=raw.device)
        add(self.cls.expand(b, -1, -1), "cls", one)

        g, q = block(raw, "global")[:, 0], block(z, "global")[:, 0]
        task = ids(g[:, G_TASK]) + TASK_OFFSET * ids(g[:, G_BATTLE])
        gv = torch.cat([q.index_select(1, enc.global_idx), enc.screen(ids(g[:, G_SCREEN])), enc.room(ids(g[:, G_ROOM])),
                        enc.event(ids(g[:, G_EVENT])), enc.boss(ids(g[:, G_BOSS])), enc.task(task)], -1)
        add(self.global_proj(gv).unsqueeze(1), "global", one)

        w = enc.card.weight
        n = w.shape[0]
        table = enc.pile_row(torch.cat([enc.facts, torch.cat([w, w]),
                                        torch.arange(2 * n, device=w.device).ge(n).float().unsqueeze(-1)], -1))
        piles = []
        for name in ("deck", "discard", "exhaust"):
            r = block(raw, name)
            piles.append(pool(table, ids(r[..., 0]) + n * ids(r[..., 1]).clamp(max=1), r[..., 0] > 0))
        add(self.pile_proj(torch.stack(piles, 1)), "pile", torch.ones(b, len(piles), dtype=torch.bool, device=raw.device))

        # The draw pile is an unordered set: one token per card, with no slot that could stand for an order.
        r = block(raw, "draw")[:, :keep[5]]
        draw_idx = ids(r[..., 0]) + n * ids(r[..., 1]).clamp(max=1)
        add(self.draw_proj(table[draw_idx]), "draw", r[..., 0] > 0)

        r = block(raw, "relics")[:, :keep[0]]
        add(self.relic_proj(enc.relics(ids(r[..., 0]))), "relic", r[..., 0] > 0)

        r = block(raw, "hand")[:, :keep[1]]
        add(self.hand_proj(enc.hand_rows(raw, z))[:, :keep[1]], "hand", r[..., 0] > 0)

        r = block(raw, "monsters")[:, :keep[2]]
        add(self.monster_proj(enc.monster_rows(raw, z))[:, :keep[2]], "monster", r[..., 0] > 0)

        r, q = block(raw, "choices")[:, :keep[3]], block(z, "choices")[:, :keep[3]]
        bi, ci = (r[..., 0] > 0).nonzero(as_tuple=True)
        kind, a0 = ids(r[bi, ci, 0]), ids(r[bi, ci, 1])
        is_card = (kind == K_CARD) | (kind == K_MATCH)
        card = enc.cards(a0 * is_card, ids(r[bi, ci, 2]).clamp(min=0) * is_card)
        relic = enc.relics(a0 * (kind == K_RELIC))
        potion = enc.potions(a0 * (kind == K_POTION))
        row = enc.choice_row(torch.cat([enc.kind(kind), card, relic, potion, q[bi, ci, 1:]], -1))
        slots = row.new_zeros(b * r.shape[1], row.shape[-1]).index_add(0, bi * r.shape[1] + ci, row)
        add(self.choice_proj(slots.view(b, r.shape[1], row.shape[-1])), "choice", r[..., 0] > 0)   # 0 wide: no choices

        g0 = block(raw, "global")[:, 0]
        add(self.potion_proj(enc.potion_rows(raw))[:, :keep[4]], "potion",
            g0[:, G_POTIONS:G_POTIONS + N_POTION_SLOTS][:, :keep[4]] > 0)

        add(self.flat_proj(e).unsqueeze(1), "flat", one)

        x = torch.cat(tokens, 1) + self.type_emb(torch.cat(types, 1))
        out = self.encoder(x, src_key_padding_mask=torch.cat(pads, 1))
        return self.norm(out[:, 0])

    def forward_static(self, e, raw, z, enc, keep):
        """The same output as ``forward(keep=...)`` with no data-dependent shape: the choice rows are built whole and
        masked instead of gathered with ``nonzero``, so a call can be captured as a CUDA graph."""
        ids = lambda x: x.long()  # noqa: E731
        b = raw.shape[0]
        tokens, pads, types = [], [], []

        def add(t, group, valid):
            tokens.append(t)
            pads.append(~valid)
            types.append(torch.full(valid.shape, self.GROUPS.index(group), device=raw.device))

        one = torch.ones(b, 1, dtype=torch.bool, device=raw.device)
        add(self.cls.expand(b, -1, -1), "cls", one)

        g, q = block(raw, "global")[:, 0], block(z, "global")[:, 0]
        task = ids(g[:, G_TASK]) + TASK_OFFSET * ids(g[:, G_BATTLE])
        gv = torch.cat([q.index_select(1, enc.global_idx), enc.screen(ids(g[:, G_SCREEN])), enc.room(ids(g[:, G_ROOM])),
                        enc.event(ids(g[:, G_EVENT])), enc.boss(ids(g[:, G_BOSS])), enc.task(task)], -1)
        add(self.global_proj(gv).unsqueeze(1), "global", one)

        w = enc.card.weight
        n = w.shape[0]
        table = enc.pile_row(torch.cat([enc.facts, torch.cat([w, w]),
                                        torch.arange(2 * n, device=w.device).ge(n).float().unsqueeze(-1)], -1))
        piles = []
        for name in ("deck", "discard", "exhaust"):
            r = block(raw, name)
            piles.append(pool(table, ids(r[..., 0]) + n * ids(r[..., 1]).clamp(max=1), r[..., 0] > 0))
        add(self.pile_proj(torch.stack(piles, 1)), "pile", torch.ones(b, len(piles), dtype=torch.bool, device=raw.device))

        # The draw pile is an unordered set: one token per card, with no slot that could stand for an order.
        r = block(raw, "draw")[:, :keep[5]]
        draw_idx = ids(r[..., 0]) + n * ids(r[..., 1]).clamp(max=1)
        add(self.draw_proj(table[draw_idx]), "draw", r[..., 0] > 0)

        r = block(raw, "relics")[:, :keep[0]]
        add(self.relic_proj(enc.relics(ids(r[..., 0]))), "relic", r[..., 0] > 0)

        r = block(raw, "hand")[:, :keep[1]]
        add(self.hand_proj(enc.hand_rows(raw, z))[:, :keep[1]], "hand", r[..., 0] > 0)

        r = block(raw, "monsters")[:, :keep[2]]
        add(self.monster_proj(enc.monster_rows(raw, z))[:, :keep[2]], "monster", r[..., 0] > 0)

        r, q = block(raw, "choices")[:, :keep[3]], block(z, "choices")[:, :keep[3]]
        valid = r[..., 0] > 0
        kind, a0 = ids(r[..., 0]), ids(r[..., 1])
        is_card = ((kind == K_CARD) | (kind == K_MATCH)) & valid
        card = enc.cards(a0 * is_card, ids(r[..., 2]).clamp(min=0) * is_card)
        relic = enc.relics(a0 * ((kind == K_RELIC) & valid))
        potion = enc.potions(a0 * ((kind == K_POTION) & valid))
        row = enc.choice_row(torch.cat([enc.kind(kind), card, relic, potion, q[..., 1:]], -1)) * valid.unsqueeze(-1)
        add(self.choice_proj(row), "choice", valid)

        g0 = block(raw, "global")[:, 0]
        add(self.potion_proj(enc.potion_rows(raw))[:, :keep[4]], "potion",
            g0[:, G_POTIONS:G_POTIONS + N_POTION_SLOTS][:, :keep[4]] > 0)

        add(self.flat_proj(e).unsqueeze(1), "flat", one)

        x = torch.cat(tokens, 1) + self.type_emb(torch.cat(types, 1))
        out = self.encoder(x, src_key_padding_mask=torch.cat(pads, 1))
        return self.norm(out[:, 0])


class EmbedAgent(nn.Module):
    """Separate policy and value networks. Each has an encoder of its own, or with
    shared one encoder for both, which runs once when dist_value asks for both outputs."""

    def __init__(self, hidden=1024, shared=False, attn=False, card_vec=CARD_VEC, hand_set=False, choice_set=False,
                 potion_set=False, transformer=False, d_model=256, n_layers=4, n_heads=4, ff_mult=4, dropout=0.0,
                 card_extra=None, select_head=False, combat_heads=False):
        super().__init__()
        self.norm = RunningNorm(OBS_SIZE)
        assert attn or not choice_set, "choice_set: offered cards are scored by the attention head"
        self.choice_set = choice_set
        self.slot_blocks = ("hand",) * hand_set + ("monsters",) * (hand_set or potion_set) + ("choices",) * choice_set
        self.potion_set = potion_set
        self.transformer = transformer
        self.pi_enc = ObsEncoder(card_vec, hand_set, choice_set, potion_set, card_extra)
        size = self.pi_enc.facts.shape[1] + card_vec
        body_size = d_model if transformer else hidden // 2
        self.attn = (DeckAttention(size, body_size, ctx_out=128, numbers=2) if choice_set else
                     DeckAttention(size, self.pi_enc.out_size)) if attn else None
        self.v_enc = self.pi_enc if shared else ObsEncoder(card_vec, hand_set, choice_set, potion_set, card_extra)
        self.play = PlayHead(body_size) if hand_set else None
        self.potion = PotionHead(body_size) if potion_set else None

        if transformer:
            self.pi_body = TokenTransformer(self.pi_enc, d_model, n_layers, n_heads, ff_mult, dropout)
            self.v_body = self.pi_body if shared else TokenTransformer(
                self.v_enc, d_model, n_layers, n_heads, ff_mult, dropout)
        else:
            def trunk():
                return nn.Sequential(nn.Linear(self.pi_enc.out_size, hidden), nn.ReLU(), nn.Linear(hidden, hidden // 2),
                                     nn.ReLU(), nn.Linear(hidden // 2, hidden // 2), nn.ReLU())
            self.pi_body, self.v_body = trunk(), trunk()
        self.pi = nn.Linear(body_size, N_ACTIONS)
        self.v = nn.Linear(body_size, 1)
        # Long-term macro value: predicts the run's final floor / 56 from an out-of-combat state. Trained by a small
        # supervised auxiliary loss on states of runs that ended (train.py --w-every); it is a readout of the same trunk.
        self.w = nn.Linear(body_size, 1)
        # Auxiliary card-select head: scores every choice slot from the same choice row + trunk context. Trained by a
        # supervised loss on CARD_SELECT screens (train.py --select-data); not used by the PPO action head yet.
        self.select = (nn.Sequential(nn.Linear(int(self.pi_enc.choice_row[0].out_features) + body_size, 64),
                                     nn.ReLU(), nn.Linear(64, 1)) if select_head else None)
        # Auxiliary combat heads (train.py --aux-* weights): scalar predictions of this turn's unblocked
        # incoming attack fraction and the post-fight HP fraction. They read the shared policy trunk and
        # are trained by auxiliary losses only; they do not take part in the action distribution.
        self.combat_heads = bool(combat_heads)
        self.dmg = self.post_hp = None
        if self.combat_heads:
            def aux_head():
                h = nn.Sequential(nn.Linear(body_size, 64), nn.ReLU(), nn.Linear(64, 1))
                nn.init.orthogonal_(h[2].weight, 0.01)
                nn.init.zeros_(h[2].bias)
                return h
            self.dmg, self.post_hp = aux_head(), aux_head()
        nn.init.orthogonal_(self.pi.weight, 0.01)
        nn.init.zeros_(self.pi.bias)
        nn.init.orthogonal_(self.v.weight, 1.0)
        nn.init.orthogonal_(self.w.weight, 0.01)
        nn.init.zeros_(self.w.bias)

    def select_scores(self, obs, mask=None, keep=None):
        """[batch, choice slots]: the auxiliary select head's score per choice slot (``None`` head -> raises)."""
        assert self.select is not None, "build the model with select_head=True"
        z = self._z(obs)
        e = self.pi_enc(obs, z)
        body = self._body(self.pi_body, self.pi_enc, e, obs, z, keep)
        rows = self.pi_enc.choice_rows(obs, z)
        ctx = body.unsqueeze(1).expand(-1, rows.shape[1], -1)
        s = self.select(torch.cat([rows, ctx], -1)).squeeze(-1)
        if mask is not None:
            s = s.masked_fill(~mask[:, ACT_CHOICE:ACT_CHOICE + rows.shape[1]], float("-inf"))
        return s

    def _body(self, net, enc, e, obs, z, keep=None):
        return net(e, obs, z, enc, keep) if self.transformer else net(e)

    def _z(self, obs):
        """The normalised observation. With hand_set (hand, monsters) and choice_set (choices) those columns use one mean
        and variance across their slots: RunningNorm keeps them per slot, and slot 9 is nearly always empty, so the same
        cost would read as a different number there."""
        z = self.norm(obs)
        if not self.slot_blocks:
            return z
        z = z.clone()
        for name in self.slot_blocks:
            off, rows, width = L[name]
            n = rows * width
            m, var = self.norm.mean[off:off + n].view(rows, width), self.norm.var[off:off + n].view(rows, width)
            mean = m.mean(0)
            var = (var + (m - mean) ** 2).mean(0)
            z[:, off:off + n] = ((obs[:, off:off + n].view(-1, rows, width) - mean) / torch.sqrt(var + 1e-6)).clamp(-10, 10).flatten(1)
        return z

    def value(self, obs, keep=None):
        z = self._z(obs)
        e = self.v_enc(obs, z)
        return self.v(self._body(self.v_body, self.v_enc, e, obs, z, keep)).squeeze(-1)

    def macro(self, obs, keep=None, detach_body=False):
        """Predicted final floor / 56 from an out-of-combat state (sigmoid, so it is bounded to the floor range).
        detach_body: train only the readout, leaving the policy trunk to PPO (the auxiliary optimizer's default)."""
        if detach_body:
            with torch.no_grad():
                z = self._z(obs)
                e = self.pi_enc(obs, z)
                body = self._body(self.pi_body, self.pi_enc, e, obs, z, keep)
        else:
            z = self._z(obs)
            e = self.pi_enc(obs, z)
            body = self._body(self.pi_body, self.pi_enc, e, obs, z, keep)
        return torch.sigmoid(self.w(body)).squeeze(-1)

    def dist(self, obs, mask, keep=None):
        z = self._z(obs)
        return self._dist(self.pi_enc(obs, z), mask, obs, z, keep=keep)

    def dist_value(self, obs, mask, keep=None):
        z = self._z(obs)
        e = self.pi_enc(obs, z)
        body = self._body(self.pi_body, self.pi_enc, e, obs, z, keep)
        if self.v_enc is self.pi_enc and self.v_body is self.pi_body:
            v = self.v(body).squeeze(-1)
        else:
            ev = e if self.v_enc is self.pi_enc else self.v_enc(obs, z)
            v = self.v(self._body(self.v_body, self.v_enc, ev, obs, z, keep)).squeeze(-1)
        return self._dist(e, mask, obs, z, body=body, keep=keep), v

    def combat_aux(self, obs, keep=None, detach_body=False):
        """(dmg_pred, post_hp_pred) for a batch of full observations; each in [0, 1]."""
        if not self.combat_heads:
            raise RuntimeError("model was built without combat_heads=True")
        if detach_body:
            with torch.no_grad():
                z = self._z(obs)
                e = self.pi_enc(obs, z)
                body = self._body(self.pi_body, self.pi_enc, e, obs, z, keep)
        else:
            z = self._z(obs)
            e = self.pi_enc(obs, z)
            body = self._body(self.pi_body, self.pi_enc, e, obs, z, keep)
        return torch.sigmoid(self.dmg(body)).squeeze(-1), torch.sigmoid(self.post_hp(body)).squeeze(-1)

    def dist_value_aux(self, obs, mask, keep=None):
        """``dist_value`` plus the two auxiliary combat predictions from the same trunk forward.

        Used by ``ppo.update`` when the combat auxiliary losses are active, so the policy/value forward is
        shared with the auxiliary heads instead of running the trunk a second time.
        """
        if not self.combat_heads:
            raise RuntimeError("model was built without combat_heads=True")
        z = self._z(obs)
        e = self.pi_enc(obs, z)
        body = self._body(self.pi_body, self.pi_enc, e, obs, z, keep)
        if self.v_enc is self.pi_enc and self.v_body is self.pi_body:
            v = self.v(body).squeeze(-1)
        else:
            ev = e if self.v_enc is self.pi_enc else self.v_enc(obs, z)
            v = self.v(self._body(self.v_body, self.v_enc, ev, obs, z, keep)).squeeze(-1)
        dist = self._dist(e, mask, obs, z, body=body, keep=keep)
        return (dist, v, torch.sigmoid(self.dmg(body)).squeeze(-1),
                torch.sigmoid(self.post_hp(body)).squeeze(-1))

    def dist_value_static(self, obs, mask, keep):
        """``dist_value`` for one fixed token layout: every head scores all of its slots and masks, there is no
        ``nonzero`` and no data-dependent shape, so a call can be captured as a CUDA graph. Same numbers as
        ``dist_value`` (verify/static_check.py)."""
        assert self.transformer and self.play is not None and self.potion is not None, "the static path is the transformer's"
        z = self._z(obs)
        e = self.pi_enc.forward_static(obs, z, keep)
        body = self.pi_body.forward_static(e, obs, z, self.pi_enc, keep)
        v = self.v(body).squeeze(-1)
        logits = self.pi(body).float()
        logits = torch.cat([logits[:, :ACT_POTION] * 0, logits[:, ACT_POTION:]], 1) \
            + self.play.forward_static(self.pi_enc, obs, z, body).float()
        logits = torch.cat([logits[:, :ACT_POTION], logits[:, ACT_POTION:ACT_END_TURN] * 0, logits[:, ACT_END_TURN:]], 1) \
            + self.potion.forward_static(self.pi_enc, obs, z, body).float()
        if self.choice_set:   # offered cards get no score of their own slot
            card = block(obs, "choices")[..., 0] == K_CARD
            logits = logits * torch.cat([card.new_ones(card.shape[0], ACT_CHOICE), ~card,
                                         card.new_ones(card.shape[0], N_ACTIONS - ACT_CHOICE - card.shape[1])], 1)
        if self.attn is not None:
            logits = logits + self.attn.forward_static(self.pi_enc, obs, body if self.choice_set else e, keep[3])
        return logits.masked_fill(~mask, -1e9), v

    def _dist(self, e, mask, obs, z, body=None, keep=None):
        body = body if body is not None else self._body(self.pi_body, self.pi_enc, e, obs, z, keep)
        logits = self.pi(body).float()
        if self.play is not None:
            logits = torch.cat([logits[:, :ACT_POTION] * 0, logits[:, ACT_POTION:]], 1) + self.play(self.pi_enc, obs, z, body, mask).float()
        if self.potion is not None:
            logits = torch.cat([logits[:, :ACT_POTION], logits[:, ACT_POTION:ACT_END_TURN] * 0, logits[:, ACT_END_TURN:]], 1) + self.potion(self.pi_enc, obs, z, body, mask).float()
        if self.choice_set:   # offered cards get no score of their own slot
            card = block(obs, "choices")[..., 0] == K_CARD
            logits = logits * torch.cat([card.new_ones(card.shape[0], ACT_CHOICE), ~card,
                                         card.new_ones(card.shape[0], N_ACTIONS - ACT_CHOICE - card.shape[1])], 1)
        if self.attn is not None:
            logits = logits + self.attn(self.pi_enc, obs, body if self.choice_set else e).float()
        logits = logits.masked_fill(~mask, -1e9)
        return torch.distributions.Categorical(logits=logits)


class StaticPolicy(nn.Module):
    """The update's view of the model for one fixed token layout: (obs, mask) -> (logits, value). A plain module so that
    ``torch.cuda.make_graphed_callables`` can capture its forward and backward. ``amp`` puts the autocast inside, so the
    captured kernels are the bf16 ones."""

    def __init__(self, agent, keep, amp=False):
        super().__init__()
        self.agent, self.keep, self.amp = agent, tuple(keep), amp

    def forward(self, obs, mask):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp and obs.device.type == "cuda"):
            return self.agent.dist_value_static(obs, mask, self.keep)


def load(path, device="cpu"):
    """The trained model from a weights.pt next to its config.json. Weights only: loading runs no pickled code."""
    path = Path(path)
    cfg = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))
    ck = torch.load(path, map_location=device, weights_only=True)
    agent = EmbedAgent(**cfg["model"]).to(device)
    agent.load_state_dict(ck["agent"])
    return agent.eval(), cfg
