"""Paired per-seed comparison of two ``eval.py`` JSONL files.

    python tools/paired_eval.py --a runs/eval_3m_1k/eval_seeds.jsonl \
        --b runs/eval_ens6_1k/eval_seeds.jsonl --asc 20 --mode greedy

Pairs are ``(ascension, seed)``.  Floor: paired mean difference (A - B), bootstrap 95% CI and an exact sign test.
Win: rates plus an exact McNemar test on the discordant seeds.  A win is ``won`` or reaching act 4 (the same convention
as ``train.ep_scalars``).  Results are split by the last act both runs reached (``--group-by min``; ``a``/``b`` use
that side's final act and are biased when the other side died earlier).
"""
import argparse
import json
import math

import numpy as np


def _load(path, asc, mode, model):
    rows, models = {}, set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            models.add(r.get("model"))
            if asc is not None and int(r["asc"]) != asc:
                continue
            if mode and r.get("mode") != mode:
                continue
            if model and r.get("model") != model:
                continue
            key = (int(r["asc"]), int(r["seed"]))
            if key in rows:
                raise SystemExit(f"{path}: duplicate key {key}")
            rows[key] = r
    if model is None and len(models) > 1:
        raise SystemExit(f"{path} has models {sorted(m for m in models if m)}; pass --a-model/--b-model")
    return rows


def _won(r):
    return bool(r.get("won")) or int(r.get("act", 0)) == 4


def _binom_two_sided(k, n):
    """Exact two-sided binomial test at p=0.5: sum of probabilities no larger than the observed one."""
    if n == 0:
        return 1.0
    denom = float(2 ** n)
    probs = [math.comb(n, i) / denom for i in range(n + 1)]
    obs = probs[k]
    return min(1.0, sum(p for p in probs if p <= obs + 1e-15))


def _mcnemar(b01, b10):
    return _binom_two_sided(min(b01, b10), b01 + b10)


def _stats(pairs, a, b, bootstrap, rng):
    n = len(pairs)
    fa = [float(a[k]["floor"]) for k in pairs]
    fb = [float(b[k]["floor"]) for k in pairs]
    d = [x - y for x, y in zip(fa, fb)]
    ma, mb = sum(fa) / n, sum(fb) / n
    md = sum(d) / n
    sd = (sum((x - md) ** 2 for x in d) / (n - 1)) ** 0.5 if n > 1 else 0.0
    se = sd / n ** 0.5 if n else 0.0
    if n:
        idx = rng.integers(0, n, (bootstrap, n))
        arr = np.asarray(d, dtype=np.float64)
        means = arr[idx].mean(1)
        lo, hi = np.percentile(means, [2.5, 97.5]).tolist()
    else:
        lo = hi = 0.0
    pos = sum(1 for x in d if x > 0)
    neg = sum(1 for x in d if x < 0)
    sign_p = _binom_two_sided(min(pos, neg), pos + neg)
    aw = [_won(a[k]) for k in pairs]
    bw = [_won(b[k]) for k in pairs]
    wa, wb = sum(aw) / n, sum(bw) / n
    b01 = sum(1 for x, y in zip(aw, bw) if x and not y)
    b10 = sum(1 for x, y in zip(aw, bw) if y and not x)
    return {"n": n, "floor_a": ma, "floor_b": mb, "diff": md, "ci95": [lo, hi], "sd": sd, "se": se,
            "sign_pos": pos, "sign_neg": neg, "sign_p": sign_p,
            "win_a": wa, "win_b": wb, "discordant_a_only": b01, "discordant_b_only": b10,
            "mcnemar_p": _mcnemar(b01, b10)}


def _print(label, s):
    print(f"{label}: n={s['n']}  floor A={s['floor_a']:.2f}  B={s['floor_b']:.2f}  "
          f"diff(A-B)={s['diff']:+.2f}  95% CI [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}]  "
          f"sign p={s['sign_p']:.4g} ({s['sign_pos']}+/{s['sign_neg']}-)")
    print(f"{'':>{len(label)}}  win A={s['win_a']:.1%}  B={s['win_b']:.1%}  "
          f"discordant {s['discordant_a_only']}/{s['discordant_b_only']}  McNemar p={s['mcnemar_p']:.4g}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--asc", type=int, default=20, help="ascension to compare (default 20; use -1 for all)")
    ap.add_argument("--mode", default="greedy", choices=("greedy", "sampled"))
    ap.add_argument("--a-model", default=None)
    ap.add_argument("--b-model", default=None)
    ap.add_argument("--a-label", default="A")
    ap.add_argument("--b-label", default="B")
    ap.add_argument("--group-by", default="min", choices=("min", "a", "b"),
                    help="split by the last act both reached (min, default), or one side's final act")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    asc = None if a.asc < 0 else a.asc
    mode = a.mode
    ra = _load(a.a, asc, mode, a.a_model)
    rb = _load(a.b, asc, mode, a.b_model)
    keys = sorted(set(ra) & set(rb))
    if not keys:
        raise SystemExit("no paired (asc, seed) rows")

    rng = np.random.default_rng(0)
    overall = _stats(keys, ra, rb, a.bootstrap, rng)
    print(f"paired: {len(keys)} seeds (asc={asc if asc is not None else 'any'}, mode={mode or 'any'})")
    _print(f"{a.a_label} vs {a.b_label}", overall)

    groups = {}
    for k in keys:
        aa, bb = int(ra[k].get("act", 0)), int(rb[k].get("act", 0))
        act_i = min(aa, bb) if a.group_by == "min" else (aa if a.group_by == "a" else bb)
        groups.setdefault((k[0], act_i), []).append(k)
    by = {}
    for (asc_i, act_i), ks in sorted(groups.items()):
        s = _stats(ks, ra, rb, a.bootstrap, rng)
        by[f"A{asc_i}/act{act_i}"] = s
        if len(ks) >= 10:
            how = "both>=" if a.group_by == "min" else a.group_by
            _print(f"  A{asc_i} act {act_i} ({how})", s)
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as f:
            json.dump({"overall": overall, "by_act": by, "a": a.a, "b": a.b,
                       "asc": asc, "mode": mode}, f, indent=1, ensure_ascii=False)
        print(f"wrote {a.json_out}")


if __name__ == "__main__":
    main()
