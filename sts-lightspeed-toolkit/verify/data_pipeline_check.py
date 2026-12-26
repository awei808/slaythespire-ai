"""Checks the v2.1 human/combat data pipeline and locked training configurations.

    python verify/data_pipeline_check.py

Run from sts-lightspeed-toolkit/. Checks:
  * every imported human run and fight row is from build_version >= 2020-11-30;
  * the v2.1 combat mix uses only the new human fights, has a seed-group-disjoint split and
    the v3.1 curriculum rows are attached to train without changing val/test;
  * full-run seed pools exist and do not overlap;
  * config_v21_full.json and config_v21_combat.json carry the locked model/reward/training
    values, and r_human_hp_by_floor equals the rebuilt human reference.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data" / "sts_human"
HUMAN = DATA / "final_2020_11_30"
MIN_BUILD = "2020-11-30"
START_BUNDLES = [
    ["Acrobatics", "Tactician", "Reflex"],
    ["Footwork", "Blur"],
    ["Grand Finale", "Backflip"],
    ["Catalyst", "Deadly Poison", "Noxious Fumes"],
]


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def check_human():
    runs = list(load_jsonl(HUMAN / "human_runs_silent_a20.jsonl"))
    assert len(runs) == 830, len(runs)
    assert all(str(r.get("build_version", ""))[:10] >= MIN_BUILD for r in runs)
    fights = list(load_jsonl(HUMAN / "fights_silent_a20.jsonl"))
    assert fights, "empty fights file"
    assert all(str(f.get("build_version", ""))[:10] >= MIN_BUILD for f in fights)
    assert all(f.get("source") == "human" for f in fights)
    from collections import Counter
    builds = Counter(str(f["build_version"]) for f in fights)
    print("human pipeline: %d runs, %d fights, builds %s" % (len(runs), len(fights), dict(sorted(builds.items()))))


def check_split(path, data_path, expect_curriculum=False):
    rows = list(load_jsonl(data_path))
    sp = json.loads(Path(path).read_text(encoding="utf-8"))
    sets = {k: {int(x) for x in sp["splits"][k]["runs"]} for k in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"])
    row_runs = {int(r["run"]) for r in rows}
    assert row_runs <= (sets["train"] | sets["val"] | sets["test"])
    # Seed groups must never cross a split boundary (AI episodes reuse seeds and human seeds are run seeds).
    seeds = sp["splits"]
    if all("run_seeds" in seeds[k] for k in ("train", "val", "test")):
        seed_sets = {k: {int(s) for v in seeds[k]["run_seeds"].values() for s in v}
                     for k in ("train", "val", "test")}
    else:
        seed_sets = {k: {int(r["run_seed"]) for r in rows
                         if int(r["run"]) in sets[k] and "run_seed" in r}
                     for k in ("train", "val", "test")}
    assert not (seed_sets["train"] & seed_sets["val"])
    assert not (seed_sets["train"] & seed_sets["test"])
    assert not (seed_sets["val"] & seed_sets["test"])
    for r in rows:
        if r.get("source") == "human":
            assert r.get("build_version"), "human scenario without build_version"
            assert str(r["build_version"])[:10] >= MIN_BUILD, r["build_version"]
    n_human = sum(1 for r in rows if r.get("source") == "human")
    cur = [r for r in rows if r.get("source") in ("synthetic_single_card_relic_v31", "synthetic_synergy_discard_v31",
                                                    "synthetic_synergy_shiv_v31", "synthetic_synergy_poison_v31")]
    if expect_curriculum:
        assert cur, "v3.1 curriculum rows missing"
        assert all(int(r["run"]) in sets["train"] for r in cur)
    print("%s: %d rows (%d human), %d curriculum, split runs %s" %
          (Path(data_path).name, len(rows), n_human, len(cur), {k: len(v) for k, v in sets.items()}))


def check_archive():
    data_path = HUMAN / "combat_v21_archive_v31.jsonl"
    split_path = HUMAN / "combat_v21_archive_v31_split.json"
    assert data_path.is_file() and split_path.is_file(), "large v2.1 archive missing"
    sp = json.loads(split_path.read_text(encoding="utf-8"))
    sets = {k: {int(x) for x in sp["splits"][k]["runs"]} for k in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"])
    all_runs = sets["train"] | sets["val"] | sets["test"]
    run_split = {r: k for k, v in sets.items() for r in v}
    seed_split = {k: set() for k in sets}
    counts = {"rows": 0, "human": 0, "v31": 0, "acts": {}, "sources": {}}
    curriculum_sources = {"synthetic_single_card_relic_v31", "synthetic_synergy_discard_v31",
                          "synthetic_synergy_shiv_v31", "synthetic_synergy_poison_v31"}
    with open(data_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            counts["rows"] += 1
            run = int(r["run"])
            assert run in all_runs, f"archive run {run} missing from split"
            split_name = run_split[run]
            src = str(r.get("source", ""))
            if "run_seed" in r:
                seed_split[split_name].add(int(r["run_seed"]))
            else:
                assert src in curriculum_sources, f"row without run_seed: source={src!r}"
            counts["sources"][src] = counts["sources"].get(src, 0) + 1
            act = str(int(r.get("act", 0)))
            counts["acts"][act] = counts["acts"].get(act, 0) + 1
            if src == "human":
                counts["human"] += 1
                assert r.get("build_version"), "archive human row without build_version"
                assert str(r["build_version"])[:10] >= MIN_BUILD, r["build_version"]
            if src == "ai":
                assert r.get("ai_bank"), "archive AI row without ai_bank provenance"
            if src in curriculum_sources:
                counts["v31"] += 1
                assert split_name == "train", "curriculum row outside train"
    assert not (seed_split["train"] & seed_split["val"])
    assert not (seed_split["train"] & seed_split["test"])
    assert not (seed_split["val"] & seed_split["test"])
    assert counts["rows"] >= 500_000, counts["rows"]
    assert counts["human"] == 7704, counts["human"]
    assert counts["v31"] >= 10_000, counts["v31"]
    for k in ("train", "val", "test"):
        declared = {int(s) for v in sp["splits"][k].get("run_seeds", {}).values() for s in v}
        assert declared == seed_split[k], (k, len(declared), len(seed_split[k]))
    ai_cores = {x["bank"]: x.get("core") for x in sp.get("inputs", {}).get("ai", [])}
    assert ai_cores and all(ai_cores.values()), "archive inputs lack AI core provenance"
    current_core = (ROOT / "sim" / "CORE_VERSION").read_text(encoding="utf-8").splitlines()[-1].strip()
    bad_core = {b: c for b, c in ai_cores.items() if c != current_core}
    assert not bad_core, f"archive AI bank core != {current_core}: {bad_core}"
    print("v2.1 archive: %d rows, %d human, %d v31, acts %s" %
          (counts["rows"], counts["human"], counts["v31"], dict(sorted(counts["acts"].items()))))
    return seed_split


def check_configs():
    ref = json.loads((ROOT / "examples" / "silent_a20" / "human_reference_a20_final.json").read_text(encoding="utf-8"))
    full = json.loads((ROOT / "examples" / "silent_a20" / "config_v21_full.json").read_text(encoding="utf-8"))
    assert full["model"]["card_extra"] == "card_facts_extra_v2.npy"
    assert full["model"]["select_head"] is True
    tr = full["training"]
    assert tr["r_cards"] == 0.008 and tr["r_cards_need_progress"] is False and tr["r_heal_scale"] == 0.0
    assert tr["r_human_hp"] == 0.2
    assert tr["r_human_hp_by_floor"] == ref["hp_by_floor"]
    assert len(tr["r_human_hp_by_floor"]) == 56
    assert tr["r_hp_by_act"] == [0.4, 0.15, 0.05, 0.0]
    assert tr["r_deck_strike"] == -0.0225 and tr["r_deck_strike_up"] == -0.03
    assert tr["r_deck_defend"] == 0.0075 and tr["r_deck_defend_up"] == 0.015
    assert tr["r_deck_upgraded"] == 0.0075
    assert full["model"].get("combat_heads") is True
    assert tr["aux_dmg_weight"] == 0.02 and tr["aux_hp_weight"] == 0.02 and tr["aux_batch"] == 256
    assert tr["start_bundles"] == START_BUNDLES and tr["start_bundle_share"] == 1.0
    prog = json.loads((ROOT / "examples" / "silent_a20" / "config_v21_full_cards_progress.json").read_text(encoding="utf-8"))
    ptr = prog["training"]
    assert ptr["start_bundles"] == START_BUNDLES and ptr["start_bundle_share"] == 1.0
    assert ptr["r_cards_need_progress"] is True and tr["r_cards_need_progress"] is False
    full_cmp, prog_cmp = json.loads(json.dumps(full)), json.loads(json.dumps(prog))
    full_cmp["training"].pop("r_cards_need_progress")
    prog_cmp["training"].pop("r_cards_need_progress")
    assert full_cmp == prog_cmp, "config_v21_full_cards_progress.json differs beyond r_cards_need_progress"
    combat = json.loads((ROOT / "examples" / "silent_a20" / "config_v21_combat.json").read_text(encoding="utf-8"))
    assert combat["cost_weight"] == 3.0 and combat["win_bonus"] == 1.0 and combat["potion_weight"] == 0.2
    assert combat["hp_margin"] == 0.0 and combat["hp_penalty"] == 5.0
    assert combat["steps"] == 1_500_000 and combat["lr"] == 3e-5 and combat["seed_copies"] == 1
    assert combat["epochs"] == 3 and combat["minibatch"] == 8192 and combat["n_envs"] == 2048 and combat["rollout"] == 64
    for key in ("data", "split_json", "load"):
        p = Path(combat[key])
        assert (p if p.is_absolute() else ROOT / p).exists(), (key, combat[key])
    print("locked configs: full=v2+reward2+start_bundles, combat=min-loss v3.1 mix ok")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_hashes():
    """Pin every v2.1 input (human/combat data, splits, seeds, locked configs, reference) to its recorded SHA256."""
    manifest = HUMAN / "v21_inputs_manifest.json"
    assert manifest.is_file(), "v21 input hash manifest missing"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    files = data.get("files") or {}
    assert files, "v21 input hash manifest has no files"
    root = ROOT.parent
    for rel, meta in files.items():
        p = root / rel
        assert p.is_file(), f"hash manifest file missing: {rel}"
        got = _sha256(p)
        assert got == meta.get("sha256"), f"hash mismatch for {rel}: {got} != {meta.get('sha256')}"
    print("v21 input hashes: %d files match %s" % (len(files), manifest.name))


def main():
    check_hashes()
    check_human()
    check_split(HUMAN / "combat_v21_mix_split.json", HUMAN / "combat_v21_mix.jsonl")
    check_split(HUMAN / "combat_v21_mix_v31_split.json", HUMAN / "combat_v21_mix_v31.jsonl", expect_curriculum=True)
    arch_seeds = check_archive()
    train = {int(x) for x in (HUMAN / "fullrun_seeds_v21_train.txt").read_text().split()}
    held = {int(x) for x in (HUMAN / "fullrun_seeds_v21_heldout.txt").read_text().split()}
    assert len(train) >= 2048 and held and not (train & held)
    assert not (train & (arch_seeds["val"] | arch_seeds["test"])), "train seed pool overlaps archive val/test"
    assert not (held & (arch_seeds["train"] | arch_seeds["val"])), "heldout seed pool overlaps archive train/val"
    assert arch_seeds["train"] <= train, "archive train seeds missing from train pool"
    assert arch_seeds["test"] <= held, "archive test seeds missing from heldout pool"
    print("fullrun seeds: train %d heldout %d disjoint and aligned with archive split" % (len(train), len(held)))
    check_configs()
    print("data pipeline check: OK")


if __name__ == "__main__":
    main()
