"""Behaviour cloning on post-2020-11-30 Silent A20 runs (out-of-combat choices only).

The human files have card/relic/route choices and per-floor HP, but no combat actions.  This script trains
three small supervised policies from those choices (new JSONL rows may include losses; ``--all-outcomes``):

  card      : score the three offered cards (or skip) from the deck/relics/HP/floor state
  route     : predict the next room type from the state and the last three rooms
  campfire  : REST / SMITH / RECALL from the same state

The simulator model is not involved here; this is an offline prior for out-of-combat play and for later
integration into the hybrid agent.

    python examples/silent_a20/human_bc.py --data D:/slaythespire-ai/data/sts_human/final_2020_11_30/human_runs_silent_a20.jsonl --all-outcomes
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from human_fights import card_of, relic_of

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT_DATA = ROOT.parent / "data" / "sts_human" / "final_2020_11_30" / "human_runs_silent_a20.jsonl"
ROOM_TYPES = ["M", "?", "R", "E", "BOSS", "$", "T"]
STARTER = {"Strike_G": 5, "Defend_G": 5, "Survivor": 1, "Neutralize": 1, "AscendersBane": 1}
SKIP_PICKS = {"", "SKIP", "NONE", None, "Singing Bowl"}
ACT_BY_FLOOR = ((16, 1), (33, 2), (50, 3), (10 ** 9, 4))


def base_card(name):
    return re.sub(r"\+\d*$", "", name or "")


def names(xs):
    return [base_card(x) for x in (xs or []) if isinstance(x, str) and x]


def act_of(floor):
    for last, act in ACT_BY_FLOOR:
        if floor <= last:
            return act
    return 4


def load_runs(path, all_outcomes=False):
    """Load a cleaned run JSONL (new) or the old columnar export.

    New rows may carry ``_source`` / ``_subset`` from ``tools/import_human_runs.py``.
    """
    p = Path(path)
    records = []
    if p.suffix.lower() in (".jsonl", ".jsonl.gz"):
        import gzip
        opener = gzip.open if p.suffix.lower().endswith(".gz") else open
        with opener(p, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    elif p.is_dir() or p.suffix.lower() == ".run":
        files = sorted(p.glob("*.run")) if p.is_dir() else [p]
        for f in files:
            d = json.load(open(f, encoding="utf-8"))
            if isinstance(d, dict):
                records.append(d)
    else:
        x = json.load(open(p, encoding="utf-8"))
        for i in range(len(x["play_id"])):
            records.append({k: x[k][str(i)] for k in x})
    runs = []
    for r in records:
        if r.get("character_chosen") != "THE_SILENT" or r.get("ascension_level") != 20:
            continue
        if not all_outcomes:
            # Keep the normal heart wins used by the old teacher.
            if not r.get("victory") or r.get("floor_reached") != 57:
                continue
            if len(r.get("path_taken") or []) != 53 or len(r.get("current_hp_per_floor") or []) != 56:
                continue
        runs.append(r)
    return runs


def split_runs(runs, seed=0, test_source=None):
    if test_source:
        test = [i for i, r in enumerate(runs) if r.get("_source") == test_source]
        rest = [i for i in range(len(runs)) if i not in set(test)]
        random.Random(seed).shuffle(rest)
        cut = int(len(rest) * 0.9)
        return rest[:cut], rest[cut:], test
    order = list(range(len(runs)))
    random.Random(seed).shuffle(order)
    n = len(order)
    a, b = int(n * 0.8), int(n * 0.9)
    return order[:a], order[a:b], order[b:]


def vocabularies(runs):
    cards, relics = set(STARTER), {"Ring of the Snake"}
    for r in runs:
        cards.update(names(r.get("master_deck")))
        relics.update(x for x in (r.get("relics") or []) if isinstance(x, str))
        for c in r.get("card_choices") or []:
            cards.update(names(c.get("not_picked")))
            if c.get("picked") not in SKIP_PICKS:
                cards.add(base_card(c["picked"]))
        for z in r.get("relics_obtained") or []:
            if isinstance(z.get("key"), str):
                relics.add(z["key"])
        for z in r.get("boss_relics") or []:
            if isinstance(z.get("picked"), str):
                relics.add(z["picked"])
            relics.update(x for x in (z.get("not_picked") or []) if isinstance(x, str))
        # A shop purchase can be a card, a relic, or a potion.  Only cards may enter the card vocabulary;
        # purchased relics are state, not deck cards (the old code added all three and treated relics as cards).
        for name in r.get("items_purchased") or []:
            if isinstance(name, str) and card_of(name)[0] is not None:
                cards.add(base_card(name))
            elif isinstance(name, str) and relic_of(name) is not None:
                relics.add(name)
        for name in r.get("items_purged") or []:
            if isinstance(name, str) and card_of(name)[0] is not None:
                cards.add(base_card(name))
        for z in r.get("event_choices") or []:
            for key in ("cards_obtained", "cards_removed", "cards_transformed", "cards_upgraded"):
                cards.update(n for n in names(z.get(key)) if card_of(n)[0] is not None)
    card_list = ["<pad>", "<unk>"] + sorted(c for c in cards if c)
    relic_list = ["<pad>", "<unk>"] + sorted(c for c in relics if c)
    return card_list, relic_list


def hp_gold(run, floor):
    hp = run.get("current_hp_per_floor") or []
    mh = run.get("max_hp_per_floor") or []
    gold = run.get("gold_per_floor") or []
    j = min(max(int(floor) - 1, 0), len(hp) - 1)
    h = hp[j] if hp else 0
    m = mh[j] if mh else 1
    g = gold[j] if gold else 0
    return (float(h) / float(m) if m else 0.0), float(m), float(g)


def relic_set(run, floor, relics):
    out = {"Ring of the Snake"}
    for z in run.get("relics_obtained") or []:
        if float(z.get("floor", 0) or 0) <= floor:
            out.add(z.get("key"))
    for k, threshold in enumerate((17, 34, 51)):
        choices = run.get("boss_relics") or []
        if floor >= threshold and k < len(choices):
            out.add(choices[k].get("picked"))
    # Event relics and shop purchases are not in relics_obtained but are worn at later screens.
    for e in run.get("event_choices") or []:
        if float(e.get("floor", 0) or 0) <= floor:
            out.update(e.get("relics_obtained") or [])
    for f, name in zip(run.get("item_purchase_floors") or [], run.get("items_purchased") or []):
        if float(f or 0) <= floor and relic_of(name) is not None:
            out.add(name)
    return {r for r in out if r in relics}


def event_ops(run, card_ids):
    """(floor, +1/-1, card) changes once each, in floor order; the card pick loop applies them as a pointer."""
    ops = []
    for f, name in zip(run.get("item_purchase_floors") or [], run.get("items_purchased") or []):
        if isinstance(name, str) and card_of(name)[0] is not None:
            card = base_card(name)
            if card in card_ids:
                ops.append((float(f), 1, card))
    for f, name in zip(run.get("items_purged_floors") or [], run.get("items_purged") or []):
        if isinstance(name, str) and card_of(name)[0] is not None:
            ops.append((float(f), -1, base_card(name)))
    for z in run.get("event_choices") or []:
        floor = float(z.get("floor", 0) or 0)
        for name in names(z.get("cards_obtained")):
            if card_of(name)[0] is not None and name in card_ids:
                ops.append((floor, 1, name))
        for name in names(z.get("cards_removed")):
            if card_of(name)[0] is not None:
                ops.append((floor, -1, name))
    return sorted(ops, key=lambda x: x[0])


def state_features(run, floor, deck, relics, card_ids, relic_ids):
    deck_vec = np.zeros(len(card_ids), np.float32)
    for name, count in deck.items():
        idx = card_ids.get(name)
        if idx is not None:
            deck_vec[idx] = min(count, 5) / 5.0
    rel_vec = np.zeros(len(relic_ids), np.float32)
    for name in relics:
        idx = relic_ids.get(name)
        if idx is not None:
            rel_vec[idx] = 1.0
    frac, max_hp, gold = hp_gold(run, floor)
    numeric = np.array([floor / 56.0, act_of(floor) / 4.0, frac, max_hp / 100.0, gold / 300.0,
                         sum(min(c, 5) for c in deck.values()) / 40.0, len(relics) / 20.0], np.float32)
    return deck_vec, rel_vec, numeric


def card_dataset(runs, indices, card_ids, relic_ids, stats):
    decks, rels, nums, opts, labels, groups = [], [], [], [], [], []
    for ri in indices:
        run = runs[ri]
        deck = Counter(STARTER)
        relics = {"Ring of the Snake"}
        choices = sorted(run.get("card_choices") or [], key=lambda z: float(z.get("floor", 0) or 0))
        ops, oi = event_ops(run, card_ids), 0
        for c in choices:
            floor = float(c.get("floor", 1) or 1)
            while oi < len(ops) and ops[oi][0] <= floor:
                _, sign, name = ops[oi]
                if sign > 0:
                    deck[name] += 1
                elif deck[name] > 0:
                    deck[name] -= 1
                oi += 1
            relics = relic_set(run, floor, relic_ids)
            dv, rv, nv = state_features(run, floor, deck, relics, card_ids, relic_ids)
            picked = c.get("picked")
            skipped = picked in SKIP_PICKS
            picked = "SKIP" if skipped else picked
            offered = [base_card(x) for x in (c.get("not_picked") or [])]
            if not skipped and base_card(picked) not in offered:
                offered.insert(0, base_card(picked))
            offered = [x for x in offered if x in card_ids][:3]
            if len(offered) < 3:
                offered += ["<pad>"] * (3 - len(offered))
            if skipped:
                label = 3
            else:
                p = base_card(picked)
                if p not in offered:
                    stats["dropped"] += 1
                    continue
                label = offered.index(p)
            decks.append(dv); rels.append(rv); nums.append(nv)
            opts.append([card_ids[x] for x in offered]); labels.append(label); groups.append(ri)
            if not skipped:
                deck[base_card(picked)] += 1
    if not decks:
        return None
    cat = lambda a, t: torch.as_tensor(np.stack(a), dtype=t)  # noqa: E731
    return TensorDataset(cat(decks, torch.float32), cat(rels, torch.float32), cat(nums, torch.float32),
                         cat(opts, torch.long), torch.as_tensor(labels, dtype=torch.long)), groups


class CardNet(nn.Module):
    def __init__(self, n_card, n_relic, d=128):
        super().__init__()
        self.emb = nn.Embedding(n_card, d, padding_idx=0)
        self.state = nn.Sequential(nn.Linear(n_card + n_relic + 7, 512), nn.ReLU(), nn.Dropout(0.1),
                                   nn.Linear(512, 256), nn.ReLU())
        self.score = nn.Sequential(nn.Linear(256 + d, 256), nn.ReLU(), nn.Linear(256, 1))
        self.skip = nn.Linear(256, 1)

    def forward(self, deck, relic, num, opts):
        s = self.state(torch.cat([deck, relic, num], 1))
        e = self.emb(opts)
        sc = self.score(torch.cat([s[:, None, :].expand(-1, 3, -1), e], 2)).squeeze(2)
        return torch.cat([sc, self.skip(s)], 1)


def route_dataset(runs, indices, card_ids):
    xs, ys, groups = [], [], []
    for ri in indices:
        run = runs[ri]
        picks = sorted(run.get("card_choices") or [], key=lambda z: float(z.get("floor", 0) or 0))
        path = run.get("path_taken") or []
        for j, room in enumerate(path):
            if room not in ROOM_TYPES:
                continue
            floor = j + 1
            # The state before the choice: previous floor's HP/gold; no future information.
            prev = max(1, floor - 1)
            frac, max_hp, gold = hp_gold(run, prev)
            deck_size = len(STARTER) + sum(1 for c in picks if float(c.get("floor", 0) or 0) < floor
                                           and c.get("picked") not in SKIP_PICKS)
            relic_count = 1 + sum(1 for z in (run.get("relics_obtained") or [])
                                  if float(z.get("floor", 0) or 0) < floor)
            last = np.zeros((3, len(ROOM_TYPES)), np.float32)
            for k, back in enumerate((3, 2, 1)):
                if j - back >= 0 and path[j - back] in ROOM_TYPES:
                    last[k, ROOM_TYPES.index(path[j - back])] = 1
            x = np.concatenate([[floor / 56.0, act_of(floor) / 4.0, frac, max_hp / 100.0, gold / 300.0,
                                 deck_size / 40.0, relic_count / 20.0], last.ravel()]).astype(np.float32)
            xs.append(x); ys.append(ROOM_TYPES.index(room)); groups.append(ri)
    if not xs:
        return None
    return TensorDataset(torch.as_tensor(np.stack(xs), dtype=torch.float32),
                         torch.as_tensor(ys, dtype=torch.long)), groups


def campfire_dataset(runs, indices, card_ids):
    xs, ys, groups = [], [], []
    for ri in indices:
        run = runs[ri]
        picks = sorted(run.get("card_choices") or [], key=lambda z: float(z.get("floor", 0) or 0))
        for c in run.get("campfire_choices") or []:
            key = c.get("key")
            if key not in ("REST", "SMITH", "RECALL"):
                continue
            floor = float(c.get("floor", 1) or 1)
            frac, max_hp, gold = hp_gold(run, max(1, int(floor) - 1))
            deck_size = len(STARTER) + sum(1 for q in picks if float(q.get("floor", 0) or 0) < floor
                                           and q.get("picked") not in SKIP_PICKS)
            relic_count = 1 + sum(1 for z in (run.get("relics_obtained") or [])
                                  if float(z.get("floor", 0) or 0) < floor)
            xs.append([floor / 56.0, act_of(floor) / 4.0, frac, max_hp / 100.0, gold / 300.0,
                       deck_size / 40.0, relic_count / 20.0])
            ys.append(("REST", "SMITH", "RECALL").index(key)); groups.append(ri)
    if not xs:
        return None
    return TensorDataset(torch.as_tensor(np.asarray(xs), dtype=torch.float32),
                         torch.as_tensor(ys, dtype=torch.long)), groups


def train_simple(model, train_set, val_set, epochs, lr, device):
    loader = DataLoader(train_set, batch_size=256, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    lossf = nn.CrossEntropyLoss()
    model.to(device)
    for epoch in range(epochs):
        model.train(); total = 0; correct = 0; loss_sum = 0.0
        for *xb, yb in loader:
            xb = [x.to(device) for x in xb]; yb = yb.to(device)
            opt.zero_grad(); logits = model(*xb); loss = lossf(logits, yb)
            loss.backward(); opt.step()
            loss_sum += loss.item() * len(yb); total += len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
        print(f"  epoch {epoch+1}/{epochs} loss {loss_sum/total:.4f} acc {correct/total:.4f}", flush=True)
    return model


@torch.no_grad()
def eval_simple(model, ds, device):
    model.eval(); loader = DataLoader(ds, batch_size=512)
    correct = top3 = total = 0
    for *xb, yb in loader:
        xb = [x.to(device) for x in xb]; yb = yb.to(device)
        logits = model(*xb)
        correct += (logits.argmax(1) == yb).sum().item()
        top3 += (logits.topk(min(3, logits.shape[1]), 1).indices == yb[:, None]).any(1).sum().item()
        total += len(yb)
    return {"n": total, "top1": correct / total, "top3": top3 / total}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--out", default=str(ROOT / "runs" / "human_bc_final"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--all-outcomes", action="store_true",
                    help="use every Silent A20 run, not only floor-57 wins")
    ap.add_argument("--test-source", default=None,
                    help="hold out one importer source (e.g. mat1g3r) instead of a random 10%% test")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    runs = load_runs(a.data, all_outcomes=a.all_outcomes)
    tr, va, te = split_runs(runs, seed=a.seed, test_source=a.test_source)
    print(f"runs {len(runs)} train {len(tr)} val {len(va)} test {len(te)}", flush=True)
    card_list, relic_list = vocabularies(runs)
    card_ids = {c: i for i, c in enumerate(card_list)}
    relic_ids = {r: i for i, r in enumerate(relic_list)}
    print(f"cards {len(card_list)} relics {len(relic_list)}", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    metrics = {}

    stats = Counter()
    ds_tr, _ = card_dataset(runs, tr, card_ids, relic_ids, stats)
    ds_va, _ = card_dataset(runs, va, card_ids, relic_ids, stats)
    ds_te, _ = card_dataset(runs, te, card_ids, relic_ids, stats)
    if ds_tr:
        print(f"card train {len(ds_tr)} val {len(ds_va)} test {len(ds_te)} dropped {stats['dropped']}", flush=True)
        model = CardNet(len(card_list), len(relic_list)).to(device)
        train_simple(model, ds_tr, ds_va, a.epochs, a.lr, device)
        metrics["card"] = {"train": len(ds_tr), "n_val": len(ds_va), "n_test": len(ds_te),
                           "val": eval_simple(model, ds_va, device), "test": eval_simple(model, ds_te, device)}
        torch.save({"card": card_list, "relic": relic_list, "state": model.state_dict()}, out / "card.pt")
        print("card", metrics["card"], flush=True)

    ds_tr, _ = route_dataset(runs, tr, card_ids)
    ds_va, _ = route_dataset(runs, va, card_ids)
    ds_te, _ = route_dataset(runs, te, card_ids)
    if ds_tr:
        print(f"route train {len(ds_tr)} val {len(ds_va)} test {len(ds_te)}", flush=True)
        model = nn.Sequential(nn.Linear(7 + 3 * len(ROOM_TYPES), 128), nn.ReLU(), nn.Dropout(0.1),
                              nn.Linear(128, 7)).to(device)
        train_simple(model, ds_tr, ds_va, a.epochs, a.lr, device)
        metrics["route"] = {"train": len(ds_tr), "test": eval_simple(model, ds_te, device)}
        torch.save({"rooms": ROOM_TYPES, "state": model.state_dict()}, out / "route.pt")
        print("route", metrics["route"], flush=True)

    ds_tr, _ = campfire_dataset(runs, tr, card_ids)
    ds_va, _ = campfire_dataset(runs, va, card_ids)
    ds_te, _ = campfire_dataset(runs, te, card_ids)
    if ds_tr:
        print(f"campfire train {len(ds_tr)} val {len(ds_va)} test {len(ds_te)}", flush=True)
        model = nn.Sequential(nn.Linear(7, 64), nn.ReLU(), nn.Linear(64, 3)).to(device)
        train_simple(model, ds_tr, ds_va, a.epochs, a.lr, device)
        metrics["campfire"] = {"train": len(ds_tr), "test": eval_simple(model, ds_te, device)}
        torch.save({"choices": ["REST", "SMITH", "RECALL"], "state": model.state_dict()}, out / "campfire.pt")
        print("campfire", metrics["campfire"], flush=True)

    (out / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
