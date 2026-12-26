# Workspace operations

This is the command and environment reference for `D:/slaythespire-ai`. Current experiment status is in [PROGRESS.md](PROGRESS.md); stable constraints are in [AGENTS.md](AGENTS.md).

## Environment

- Python: `sts-lightspeed-toolkit/.venv` (Python 3.12). Do not use system Python.
- Dependencies: NumPy, PyTorch 2.9.1+cu126, CMake, Ninja, setuptools. pip uses the Tsinghua mirror.
- Python 3.12 requires `sim/pybind11` v2.13.6.
- Git Bash may have a broken PATH; prepend `/usr/bin:/bin:/c/Windows/System32:/c/Windows`.
- Use `D:/...` paths when passing paths to Python.

### Windows build

The repository's VS generator cannot find the standalone MSVC installation. Build with Ninja and the configured MSVC 14.51 toolchain:

```bash
export PATH="/d/MSVC/VC/Tools/MSVC/14.51.36231/bin/Hostx64/x64:/usr/bin:/bin:/c/Windows/System32:/c/Windows:$PATH"
export INCLUDE="D:/MSVC/VC/Tools/MSVC/14.51.36231/include;C:/Program Files (x86)/Windows Kits/10/Include/10.0.26100.0/ucrt;C:/Program Files (x86)/Windows Kits/10/Include/10.0.26100.0/um;C:/Program Files (x86)/Windows Kits/10/Include/10.0.26100.0/shared;C:/Program Files (x86)/Windows Kits/10/Include/10.0.26100.0/winrt"
export LIB="D:/MSVC/VC/Tools/MSVC/14.51.36231/lib/x64;C:/Program Files (x86)/Windows Kits/10/Lib/10.0.26100.0/ucrt/x64;C:/Program Files (x86)/Windows Kits/10/Lib/10.0.26100.0/um/x64"
cd /d/slaythespire-ai/sts-lightspeed-toolkit
.venv/Scripts/cmake.exe -S sim -B build/core -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTS_PYTHON=ON -DPYTHON_EXECUTABLE=D:/slaythespire-ai/sts-lightspeed-toolkit/.venv/Scripts/python.exe
.venv/Scripts/cmake.exe --build build/core --parallel 16
cp build/core/sts_env*.pyd build/core/sts_replay.exe build/core/sts_env_check.exe build/core/sts_bench.exe build/core/Release/
```

Linux PIC requirements and the verified UCloud 4090 setup are recorded in [the 4090 benchmark report](audit/ucloud_4090_benchmark_2026-12-09.md).

## Routine checks

Run from `sts-lightspeed-toolkit/`:

```bash
./build/core/sts_env_check.exe check 200 20 silent
./build/core/sts_env_check.exe bench 16 5 20 silent
python examples/silent_a20/train.py --selftest
python verify/fork_check.py
python verify/compact_check.py
python verify/static_check.py
python verify/reward_check.py
python verify/architecture_check.py
python verify/combat_check.py
python verify/combat_aux_check.py
python verify/curriculum_mechanics_check.py
python verify/start_bundle_check.py
python verify/ooc_check.py
python verify/ooc_rollout_check.py
python verify/data_pipeline_check.py
```

When changing the model forward path, run `compact_check.py` and `static_check.py` before training.

## v2.1 locked training configuration

The current clean v2.1 line uses the post-2020-11-30 human data (`build_version >= 2020-11-30`) and immutable config files:

- Full-run: `examples/silent_a20/config_v21_full.json` (v2 CardFacts 87 cols + select head, Reward2 keys, rebuilt human HP reference; 2026-12-22 terminal deck terms `r_deck_strike=-0.0225 / r_deck_strike_up=-0.03 / r_deck_defend=+0.0075 / r_deck_defend_up=+0.015 / r_deck_upgraded=+0.0075 (initial values ×1.5)`, paid once when a run wins or dies; 2026-12-26 SHA256 `a43e5ecf…` adds training-only `start_bundles` (4 card groups) + `start_bundle_share=1.0`: every training run gets one seed-chosen bundle appended to its starting deck, evaluation stays real; `start_share`/`thin_share` unchanged; configs without these keys keep old behavior). `train.py` uses this file by default when present; pass `--config ''` only for the legacy `config.json` baseline. Formal fresh runs with any `config_v21*` config now **require `--seed-file`** (`fullrun_seeds_v21_train.txt` for ≤2.22M steps, or the locked 10× cycle file `fullrun_seeds_v21_train_cycle10.txt`, sha256 `c95579cf…`, for ≤~22.2M steps); `--smoke` and `--resume` are exempt. A `train_config.json` now carries an input `fingerprint` (config/core/seed/bc/ooc/select/card_extra hashes etc.); `--resume` refuses any drift (legacy configs without fingerprint compare their recorded fields). `data/sts_human/final_2020_11_30/v21_inputs_manifest.json` pins the input/data/config/reference SHA256 and is checked by `verify/data_pipeline_check.py`. Training `--modifier` now scales enemy attacks/HP/block/heal/summons by **9/10** (10% easing; was 5/6), with the same 40%→20% schedule; core version is `f456349+combat-scenario+action-facts+enemy-modifier+derived-fix+modifier-9-10`.
- Combat-specialized: `examples/silent_a20/config_v21_combat.json` (v3.1 min-loss reward `cost 3 / hp_margin 0 / hp_penalty 5`, `lr 3e-5`, `combat_v21_archive_v31.jsonl` + v3.1 curriculum, `v2_archive_10m/best.pt` base). `train_combat.py` loads it by default and writes `train_config.json` with the config SHA256; pass `--config ''` only for legacy CLI defaults.
- P0 reward-card A/B (completed 2026-12-22 on a 3080 Ti server): keep `r_cards_need_progress=false`; `progress` did not improve B1k/D1599 and did not reduce card plays. Results and artifacts: [P0 A/B completion](audit/v21_p0_reward_ab_completion_2026-12-22.md), `runs/v21_2026-12-22_3080ti/ab_reward_cards/`.
- Constructed-battle mixture experiment (2026-12-24 UTC): `tools/build_mechanic_mix.py --copies 500` on `combat_v21_archive_v31` (10,000 mechanic rows =1.72%, train-only; val/test unchanged), trained 1.5M×2 seeds vs control from `runs/v2_archive_10m/best.pt`; standard 55,051-scene test pass4 26.199% vs 26.268% control; full-run transfer worse (D300 7.597 vs 7.893, B1k −0.173, D1599 −0.141). Not adopted; report `audit/v21_mech_mix_combat_2026-12-24.md`, artifacts `runs/v21_20261224_mech_mix/`. One-seed 5% `mech1500` screen: pass4 26.105% vs control s15 26.470%, D300 floor 7.530 vs 7.757; also no gain.
- Training start bundles (2026-12-26): `config_v21_full.json` hash `a43e5ecf…` / `config_v21_full_cards_progress.json` `9a99e4ec…` include `start_bundles` (`[["Acrobatics","Tactician","Reflex"],["Footwork","Blur"],["Grand Finale","Backflip"],["Catalyst","Deadly Poison","Noxious Fumes"]]`) and `start_bundle_share=1.0`; binding-only `sim/bindings/sts_env.cpp` rebuilt/synced, no core change. Every training run gets one seed-chosen bundle; evaluation remains real starter deck; bundle runs have `start_cards`, excluded from archive/RunStats; train log falls back to available episodes when `real` is empty. Checks: `verify/start_bundle_check.py`, `verify/data_pipeline_check.py`, `train.py --selftest`, `train.py --smoke`, `verify/fork_check.py`, old replay `reproduces: yes`. Report: [start bundles](audit/v21_start_bundles_2026-12-26.md).
- 8M→20M extension and 4M ablation (2026-12-24 UTC): resumed both seeds from 8M `train_state.pt` to 20,054,016 steps with same locked config/seed-file (`--resume --steps 20000000`, ~2h14m/seed); result D1599 18.920 / B1k 18.335, upgrades 2.06, old-10 target 8.14%, skip 8.30%, avg HP loss 11.530 — current best overall checkpoint (strict OOC target ≥10% not yet met). 4M single-variable A/B (from Reward2 Stage2): `config_v21_full_ab_terminal_only.json` / `config_v21_full_ab_aux_only.json`; aux-only B1k +0.368 vs P0 base, terminal-only D1599 −0.059. Reports: [4M ablation](audit/v21_ablation_2026-12-23.md), [20M extension](audit/v21_20m_extension_2026-12-24.md); archives `runs/v21_20261224_ablation/` and `runs/v21_2026-12-23_20m/`.
- 8M full-run screen (2026-12-23 UTC, 3080 Ti): from Reward2 Stage2 with `config_v21_full.json` (terminal deck ×1.5 + combat aux heads), `--no-modifier`, two seeds (`20261220`/`20261221`), `--steps 8000000 --eval-every 1000000 --micro 2048 --token-budget 393216 --mem-cap 0.9 --compact --no-graphs --seed-file <cycle10>`; actual final step 8,126,464 each (~91 min), speed ~2,468→1,640 steps/s, peak 8.4→10.2 GB, no OOM. D1599 mean 18.219 / B1k 17.765 (both above Reward2 Stage2 17.787/17.320); old-10 target pick 6.84% <10% so strict OOC gate not fully passed. Archive: `runs/v21_2026-12-23_8m/`; report: [8M results](audit/v21_aux_deck_8m_2026-12-23.md).
- Combat auxiliary heads / mechanic curriculum (2026-12-22): `train.py` enables `model.combat_heads=true` with `aux_dmg_weight/aux_hp_weight=0.02` and reads `data/sts_human/final_2020_11_30/combat_aux_human_v21.npz` (built by `python tools/build_combat_aux_data.py` from the 7,704 human fights; in `v21_inputs_manifest.json`). `python tools/build_mechanic_curriculum.py` writes `data/sts_human/synthetic_mechanic_v1.jsonl` (10 mechanics × 2 scenes); `python verify/curriculum_mechanics_check.py --write-losses` gates it (20/20 tight); `python tools/build_mechanic_mix.py --mix ... --split ... --mechanic ../data/sts_human/synthetic_mechanic_v1.jsonl --copies N --out-data ... --out-split ...` attaches it to train only. Checks: `verify/combat_aux_check.py`, `verify/compact_check.py`, `verify/static_check.py`.
- OOC card-choice teacher / select BC: `tools/train_attn_bc.py` trains only `DeckAttention` from saved select screens with tiered delayed-card sample weights: medium (`Tactician`, `Acrobatics`, `Footwork`, default `--medium-weight 3.0`), low (`Well-Laid Plans`, `Terror`, `Noxious Fumes`, `Backflip`, `Catalyst`, `Wraith Form`, default `--low-weight 1.5`), other cards no intervention (`--other-card-weight 1.0`), skip kept at `--skip-weight 4.0` (see [v2.1 training record](audit/v21_training_2026-12-17.md) and [2026-12-22 changes](audit/v21_next_round_changes_2026-12-22.md)); `train.py` adds `--select-bc-attn-only` (freeze shared encoder/heads for policy BC) and `--select-repeats` (select-data updates per iteration). Recovered 2026-12-17 weights/logs/evals are in `runs/v21_2026-12-17_weights/` (weights under `release_stage/weights/`, logs `release_stage/logs/`, key D300/B1k/D JSONLs `release_stage/evals/`).

The reconstruction pipeline is reproducible from `sts-lightspeed-toolkit/`:

```bash
python examples/silent_a20/human_fights.py --data ../data/sts_human/final_2020_11_30/human_runs_silent_a20.jsonl   --out ../data/sts_human/final_2020_11_30/fights_silent_a20.jsonl --all-outcomes --report
python tools/mix_combat_data.py --ai ../data/sts_human/final_2020_11_30/ai_fights_46m_full_v21.jsonl   --human ../data/sts_human/final_2020_11_30/fights_silent_a20.jsonl   --out ../data/sts_human/final_2020_11_30/combat_v21_mix.jsonl   --split-json ../data/sts_human/final_2020_11_30/combat_v21_mix_split.json   --human-frac 0.12 --group-by-seed --min-build 2020-11-30
python tools/build_v3_training_mix.py --mix ../data/sts_human/final_2020_11_30/combat_v21_mix.jsonl   --split ../data/sts_human/final_2020_11_30/combat_v21_mix_split.json --v3-dir ../data/sts_human --v3-suffix v31   --copies 19 --out-data ../data/sts_human/final_2020_11_30/combat_v21_mix_v31.jsonl   --out-split ../data/sts_human/final_2020_11_30/combat_v21_mix_v31_split.json
python tools/build_v21_archive.py --human ../data/sts_human/final_2020_11_30/fights_silent_a20.jsonl --ai ../data/sts_human/final_2020_11_30/ai_fights_46m_full_v21.jsonl --ai-core 'f456349+combat-scenario+action-facts+enemy-modifier+derived-fix+modifier-9-10' --ai-cap 600000 --out-data ../data/sts_human/final_2020_11_30/combat_v21_archive.jsonl --out-split ../data/sts_human/final_2020_11_30/combat_v21_archive_split.json
python tools/build_v3_training_mix.py --mix ../data/sts_human/final_2020_11_30/combat_v21_archive.jsonl --split ../data/sts_human/final_2020_11_30/combat_v21_archive_split.json --v3-dir ../data/sts_human --v3-suffix v31 --copies 150 --out-data ../data/sts_human/final_2020_11_30/combat_v21_archive_v31.jsonl --out-split ../data/sts_human/final_2020_11_30/combat_v21_archive_v31_split.json
python verify/data_pipeline_check.py
```

Confirm the actual reward keys in the checkpoint; `weights.pt["training"]` is the authoritative record.

```bash
python -c "import json; d=json.load(open('examples/silent_a20/config_v21_full.json',encoding='utf-8')); print({k:v for k,v in d['training'].items() if k.startswith('r_')})"
python -c "import torch; ck=torch.load('runs/<out>/weights.pt',map_location='cpu',weights_only=True); print({k:v for k,v in ck['training'].items() if k.startswith('r_')})"
```

The old `ai_fights_extra/` banks are legacy core-version data and are **not** included in the locked archive; only `ai_fights_46m_full_v21.jsonl` (current core, rebuilt human reference) + the 830-run human data are used.

Training command examples from earlier A0/A20 runs are retained in the [progress history](audit/progress_history.md), not listed here as current jobs. Current data/config decisions and the next locked training steps are in [PROGRESS.md](PROGRESS.md) and the [data pipeline report](audit/data_pipeline_v21_2026-12-16.md).

Training output:

- `log.jsonl` has one row per iteration; evaluation rows contain `eval` and `asc`.
- `weights.pt` records the policy and training configuration; `train_state.pt` is for optimizer-preserving resume.
- `tokens` and `micro_min` report the actual update batch load.
- Skip and picked statistics include per-run mean/min/max.
- Milestone and archive availability varies by run; check the run directory rather than assuming each scheduled milestone exists.

## Hardware notes

- Local device: RTX 4060 Laptop, 8 GB. For A0 use `--micro 256 --mem-cap 0.8`; micro must be small at process start because OOM retries do not shrink already-captured CUDA Graphs.
- For the current model on a 24 GB 4090, Graphs micro 1024 is the safe setting; 2048 may OOM. Benchmark details are in [the 4090 report](audit/ucloud_4090_benchmark_2026-12-09.md).
- AMD W7900D 48 GB was verified with `--no-graphs --micro 4096 --token-budget 393216`; long-running hipGraph evaluation failed in the tested ROCm setup. See [PROGRESS history 1.13](audit/progress_history.md#113-amd-radeon-cloud-实测与-a0-训练2026-12-06).
- Do not run another GPU training process alongside an active training job. Avoid per-iteration `torch.cuda.empty_cache()`; it substantially slowed rollout in prior measurements.

## Replay and recorder

```bash
python -m sts_rl.replay <run.json> --log
python -m sts_rl.replay <run.json> --game --delay 0
STS_TRACE=D:/slaythespire-ai/trace.log python -m sts_rl.replay <run.json> --game --delay 0
python -m oracle.build_recorder
cp build/recorder/stsrecorder.jar truth/game/mods/stsrecorder.jar
```

Game replay requires Steam and the installed Workshop mods (ModTheSpire, BaseMod, CommunicationMod). Keep Fast Mode enabled. The default replay delay is zero; use a nonzero delay only for viewing.

## Stop a training job

Background jobs do not reliably receive Ctrl+C. Create a `STOP` file under that run's output directory; the trainer finishes the current iteration, saves, then exits:

```bash
touch runs/<out>/STOP
```
