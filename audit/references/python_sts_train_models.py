"""Policies over the raw observation tables.

Everything is driven by the schema's typed column list, so a new column or table needs no model
change: ``id`` columns get a (per-vocabulary, shared) embedding, ``enum`` columns a per-enum
embedding, ``int``/``bits`` columns a symlog transform, ``bool`` columns pass through, and
``reserved`` columns are skipped, as are ``scalars.schema_version`` (a constant of the interface,
not of the game: it jumped from 4 to 256 at the v1.0 freeze) and the free-kill export's
``scalars.free_kill_*`` (schema 1.17: a training aid, not an input; any hint from it comes only
through its own embedding), and the thieves' escrow ``monsters.stolen_gold``/``gold_at_risk`` (schema
1.24, written under the env's ``gold_escrow``: the transformer reads it under its own switch, draft
13; the MLP, the old baseline, keeps its 1.23 inputs). ``MlpAgent`` flattens every row of every chosen
table into one vector; entity models (pointer heads, transformers) can reuse ``TableFeaturizer.rows``.
"""

from __future__ import annotations

import torch
from torch import nn

from sts_env import Schema

from . import valuedist

ACTIONS = 256
# Columns that are never model inputs: the interface's constant, and the free-kill export (schema
# 1.17; `sts_env.layout.free_kill_mask`), which reaches a model only through its own embedding.
SKIP_COLUMNS = {
    ("scalars", "schema_version"),
    ("scalars", "free_kill_plays_0"),
    ("scalars", "free_kill_plays_1"),
    ("scalars", "free_kill_plays_2"),
    ("scalars", "free_kill_flags"),
    ("scalars", "free_kill_exempt_0"),
    ("scalars", "free_kill_exempt_1"),
    ("scalars", "free_kill_exempt_2"),
    # The thieves' escrow (schema 1.24): the transformer's draft 13 reads it under its switch.
    ("monsters", "stolen_gold"),
    ("monsters", "gold_at_risk"),
}


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


class TableFeaturizer(nn.Module):
    def __init__(self, schema: Schema, tables: list[str], id_dim: int = 16, enum_dim: int = 8):
        super().__init__()
        self.tables = list(tables)
        vocabs: dict[str, int] = {}
        enums: dict[str, int] = {}
        self.layout: dict[str, dict] = {}
        out_dim = 0
        for name in self.tables:
            t = schema[name]
            rows = 1 if len(t.shape) == 1 else t.shape[0]
            ids = [(c.offset, c.vocab) for c in t.columns if c.kind == "id"]
            ens = [(c.offset, c.enum) for c in t.columns if c.kind == "enum"]
            nums = [
                c.offset for c in t.columns if c.kind in ("int", "bits") and (name, c.name) not in SKIP_COLUMNS
            ]
            bools = [c.offset for c in t.columns if c.kind == "bool"]
            if not t.columns:  # e.g. an untyped table: treat every entry as a number
                nums = list(range(t.shape[-1]))
            for _, v in ids:
                vocabs[v] = schema.vocabs[v]
            for _, e in ens:
                enums[e] = schema.enum_sizes[e]
            self.register_buffer(f"{name}_num", torch.tensor(nums, dtype=torch.long), persistent=False)
            self.register_buffer(f"{name}_bool", torch.tensor(bools, dtype=torch.long), persistent=False)
            per_row = len(ids) * id_dim + len(ens) * enum_dim + len(nums) + len(bools)
            self.layout[name] = {"rows": rows, "ids": ids, "enums": ens, "per_row": per_row}
            out_dim += rows * per_row
        self.vocab_emb = nn.ModuleDict({v: nn.Embedding(n, id_dim) for v, n in vocabs.items()})
        self.enum_emb = nn.ModuleDict({e: nn.Embedding(n, enum_dim) for e, n in enums.items()})
        self.sizes = {**vocabs, **enums}
        self.out_dim = out_dim

    def rows(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """Per-row features of one table: ``[B, rows, per_row]``."""
        lay = self.layout[name]
        if x.dim() == 2:  # a 1-D per-env table (scalars): one row
            x = x.unsqueeze(1)
        parts = []
        for col, v in lay["ids"]:
            parts.append(self.vocab_emb[v](x[..., col].long().clamp(0, self.sizes[v] - 1)))
        for col, e in lay["enums"]:
            parts.append(self.enum_emb[e](x[..., col].long().clamp(0, self.sizes[e] - 1)))
        num = getattr(self, f"{name}_num")
        if num.numel():
            parts.append(symlog(x.index_select(-1, num).float()))
        bools = getattr(self, f"{name}_bool")
        if bools.numel():
            parts.append(x.index_select(-1, bools).float())
        return torch.cat(parts, dim=-1)

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        b = obs[self.tables[0]].shape[0]
        return torch.cat([self.rows(n, obs[n]).reshape(b, -1) for n in self.tables], dim=-1)


def _init(layer: nn.Linear, std: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.zeros_(layer.bias)
    return layer


# `value_heads="kind"`: one value output per decision kind (DESIGN §7.1: kinds 0-15).
VALUE_HEADS = 16


class MlpAgent(nn.Module):
    """Flattened tables -> MLP -> 256 masked logits + value (CleanRL-style heads). With
    ``value_heads="kind"`` the value layer has one output per decision kind and each sample's
    ``scalars.decision_kind`` picks its head (``scalars`` must be among the tables)."""

    def __init__(self, schema: Schema, tables: list[str], hidden: int = 512, id_dim: int = 16, enum_dim: int = 8,
                 value_heads: str = "shared"):
        super().__init__()
        if value_heads not in ("shared", "kind"):
            raise ValueError(f"value_heads must be shared or kind, not {value_heads!r}")
        if value_heads == "kind" and "scalars" not in tables:
            raise ValueError("value_heads='kind' reads scalars.decision_kind: add scalars to --tables")
        self.value_heads = value_heads
        self.col_kind = schema.col("scalars", "decision_kind")
        self.feat = TableFeaturizer(schema, tables, id_dim, enum_dim)
        self.trunk = nn.Sequential(
            _init(nn.Linear(self.feat.out_dim, hidden), 2**0.5),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            _init(nn.Linear(hidden, hidden), 2**0.5),
            nn.ReLU(),
        )
        self.pi = _init(nn.Linear(hidden, ACTIONS), 0.01)
        self.v = _init(nn.Linear(hidden, VALUE_HEADS if value_heads == "kind" else 1), 1.0)

    def forward(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(self.feat(obs))
        v = self.v(h)
        if self.value_heads == "kind":
            kind = obs["scalars"][:, self.col_kind].long().clamp(0, VALUE_HEADS - 1)
            return self.pi(h), v.gather(1, kind[:, None]).squeeze(-1)
        return self.pi(h), v.squeeze(-1)


def build_agent(args: dict, schema: Schema, env=None) -> tuple[nn.Module, list[str]]:
    """The agent a run's arguments name (``ppo.py``'s ``--model``: ``mlp``, ``transformer``, or ``v2``, the entity/action
    network of `encoding.v2`, which refuses v1's head arguments) and the observation tables it
    reads. ``env`` (any `VecEnv` of the real game) supplies the action layout and the static
    tables the transformer's featurizer is built from; one is made when it is missing."""
    kind = args.get("model", "mlp")
    value_heads = args.get("value_heads") or "shared"  # a checkpoint from before the argument: one head
    policy_heads = args.get("policy_heads") or "shared"  # likewise: one W_pi
    stacks = args.get("stacks") or "one"  # likewise: one stack, the critic `v` alone
    if kind == "mlp":
        if policy_heads != "shared":
            raise ValueError(f"policy_heads={policy_heads!r} is the transformer's (W_pi); the MLP has one policy layer")
        if stacks != "one":
            raise ValueError(f"stacks={stacks!r} is the transformer's (a second value head w, or a second trunk); the MLP has one stack")
        if args.get("gauntlet"):
            raise ValueError("--gauntlet (the deck evaluator's features) is the transformer's: the MLP has no GLOBAL or action tokens")
        if args.get("xattn"):
            raise ValueError("--xattn (the per-option cross-attention) is the transformer's: the MLP has no option tokens")
        if (args.get("value_dist") or "scalar") != "scalar":
            raise ValueError(f"value_dist={args['value_dist']!r} (the HL-Gauss value head) is the transformer's: the MLP has the scalar head")
        if args.get("w_tower"):
            raise ValueError("w_tower (the W tower) is the transformer's: the MLP has no macro critic")
        if args.get("v_tower"):
            raise ValueError("v_tower (the V tower) is the transformer's: the MLP has no VALUE token")
        if args.get("a_head"):
            raise ValueError("a_head (the advantage head) is the transformer's: the MLP has no action tokens")
        tables = [t for t in args["tables"].split(",") if t]
        return MlpAgent(schema, tables, args["hidden"], value_heads=value_heads), tables
    if kind not in ("transformer", "v2"):
        raise ValueError(f"unknown model {kind!r}")
    import sts_env

    from .encoding.model import TransformerAgent

    env = env or sts_env.VecEnv(1, num_threads=1)
    if env.game != "sts":
        raise ValueError("the transformer encodes the real game's tables; use --model mlp for the toy game")
    if kind == "v2":  # the entity/action network (`encoding.v2`): v1's heads refused by name, the v2 flags at their defaults
        from .encoding.v2 import EntityActionAgent, refuse_v1_args, v2_kwargs

        refuse_v1_args(args)
        agent = EntityActionAgent(
            schema, env.action_layout(), env.static_tables(), sts_env.vocab_names(), d_model=args["d_model"], heads=args["heads"],
            cfg=parse_encoding(args.get("enc")), pad_multiple=args.get("pad_multiple", 1), amp=bool(args.get("amp", 0)),
            value_heads=value_heads, value_dist=valuedist.from_args(args), arch=arch_of(args), **v2_kwargs(args),
        )
        return agent, agent.tables
    gauntlet = None
    if args.get("gauntlet"):  # the frozen deck evaluator (`encoding.gauntlet`), its file checked against the recorded digest
        import os

        from .encoding.gauntlet import load_evaluator

        # STS_GAUNTLET_PATH: the file at another path (another box, a moved run), still checked by the digest.
        gauntlet = load_evaluator(os.environ.get("STS_GAUNTLET_PATH") or args["gauntlet"], expect=args.get("gauntlet_sha256"))
    xattn = xattn_cfg = None
    if args.get("xattn"):  # the per-option cross-attention's frozen evaluator (`encoding.xattn`), digest-checked alike
        import os

        from .encoding.gauntlet import load_evaluator

        # STS_XATTN_PATH (eval.py --xattn): the file at another path, still checked by the digest.
        xattn = load_evaluator(os.environ.get("STS_XATTN_PATH") or args["xattn"], expect=args.get("xattn_sha256"))
        xattn_cfg = xattn_config(args)
    agent = TransformerAgent(
        schema, env.action_layout(), env.static_tables(), sts_env.vocab_names(),
        d_model=args["d_model"], layers=args["layers"], heads=args["heads"],
        cfg=parse_encoding(args.get("enc")), pad_multiple=args.get("pad_multiple", 1), amp=bool(args.get("amp", 0)),
        buckets=args.get("buckets", 1), value_heads=value_heads, policy_heads=policy_heads, stacks=stacks, gauntlet=gauntlet,
        gauntlet_bf16=int(args.get("gauntlet_bf16", 1)), gauntlet_options=args.get("gauntlet_options") or "roots",
        gauntlet_compile=int(args.get("gauntlet_compile") or 0), xattn=xattn, xattn_cfg=xattn_cfg, arch=arch_of(args),
        value_dist=valuedist.from_args(args),  # None: the scalar head (and a checkpoint from before --value-dist)
        w_tower=int(args.get("w_tower") or 0), w_tower_detach=bool(args.get("w_tower_detach") or 0),  # (none before the flag)
        a_head=int(args.get("a_head") or 0),  # the advantage head (none before the flag)
        # its architecture (mlp before the flag) and the option architecture's settings (their defaults before them)
        a_arch=args.get("a_arch") or "mlp", a_opt_depth=_int_or(args.get("a_opt_depth"), 2),
        a_cross_depth=_int_or(args.get("a_cross_depth"), 1), a_tower_value=args.get("a_tower_value"),
        wi=int(args.get("wi") or 0),  # the WhatIf tokens' encoder (none before the flag; distill_train's --wi 1)
        v_tower=int(args.get("v_tower") or 0),  # the V tower (none before the flag; vtrunk fit --v-tower N)
        # the W tower's own inputs (none before the flags; module docs "The W tower's own inputs")
        w_boss=int(args.get("w_boss") or 0), w_map=int(args.get("w_map") or 0),
    )
    return agent, agent.tables


def _int_or(v, default: int) -> int:
    """``int(v)``, or ``default`` where ``v`` is None (a recorded 0 stays 0)."""
    return default if v is None else int(v)


def arch_of(args: dict) -> dict:
    """The trunk's architecture switches a run's arguments name (`encoding.model.ARCH`; a missing one, as in every
    checkpoint from before them, at its default: the block of before)."""
    from .encoding.model import ARCH

    return {k: (args.get(k) if args.get(k) is not None else v) for k, v in ARCH.items()}


# The cross-attention's settings a run records (``ppo.py --xattn-*``) and their defaults (`encoding.xattn.XattnConfig`).
XATTN_ARGS = {"xattn_layers": ("layers", 2), "xattn_heads": ("heads", 4), "xattn_stats": ("stats", "q15,q50,p_death"),
              "xattn_prior": ("prior", 1), "xattn_kinds": ("kinds", "CARD_REWARD,SHOP,DECK_SELECT,BOSS_RELIC"),
              "xattn_class_rule": ("class_rule", 1),
              # A checkpoint without the setting predates it and was trained with split tokens; new runs record theirs
              # (the trainer's default is merged since 2026-10-16).
              "xattn_stat_tokens": ("stat_tokens", "split")}


def xattn_config(args: dict) -> dict:
    """`encoding.xattn.config_of`'s keyword arguments from a run's arguments (a missing one at its default)."""
    return {key: (args.get(name) if args.get(name) is not None else default) for name, (key, default) in XATTN_ARGS.items()}


def parse_encoding(spec: str | None):
    """``"hints=0,numbers=own"`` -> `EncodingConfig` (the spec's switches; None -> the baseline)."""
    from .encoding.featurizer import EncodingConfig

    cfg = EncodingConfig()
    for part in (spec or "").split(","):
        if not part.strip():
            continue
        k, v = (x.strip() for x in part.split("="))
        if not hasattr(cfg, k):
            raise ValueError(f"unknown encoding switch {k!r} (have: {sorted(vars(cfg))})")
        setattr(cfg, k, v if isinstance(getattr(cfg, k), str) else bool(int(v)))
    cfg.__post_init__()  # validates the string switches
    return cfg


# -- masked categorical (masked logits, no distribution object in the hot path) ------------
NEG = -1e9


def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return logits.float().masked_fill(mask == 0, NEG)


def center_adv(adv: torch.Tensor, logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """The advantage head's output centered by the policy (`encoding.model` module docs "The advantage head"):
    ``A_c = A - sum_a pi(a) A(a)`` ``[B, 256]`` in ``adv``'s dtype (the agent's float32), ``pi`` the softmax of
    ``logits`` over the legal actions (``mask``; `masked_logits`), so ``sum_a pi(a) A_c(a) = 0`` at every row; 0 at the
    illegal actions. ``adv``: the head's raw output (``agent(obs, adv=True)[2]``, 0 off the legal set)."""
    legal = mask != 0
    a = adv.masked_fill(~legal, 0.0)
    p = torch.softmax(masked_logits(logits, mask), -1).to(a.dtype).masked_fill(~legal, 0.0)
    return (a - (p * a).sum(-1, keepdim=True)).masked_fill(~legal, 0.0)


def sample(logits: torch.Tensor) -> torch.Tensor:
    """Gumbel-max sample from (already masked) logits."""
    u = torch.rand_like(logits).clamp_(1e-9, 1.0 - 1e-9)
    return (logits - torch.log(-torch.log(u))).argmax(-1)


def log_prob(logits: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(logits, -1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)


def entropy(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    logp = torch.log_softmax(logits, -1)
    return -(logp.exp() * logp).masked_fill(mask == 0, 0.0).sum(-1)
