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
```

When changing the model forward path, run `compact_check.py` and `static_check.py` before training.

## Training configuration and records

New full-run training uses the default `examples/silent_a20/config.json`. `--config` is reserved for explicit A/B variants, and the variant must be recorded in the run directory. Confirm the actual reward keys in the checkpoint; `weights.pt["training"]` is the authoritative record.

```bash
python -c "import json; d=json.load(open('examples/silent_a20/config.json',encoding='utf-8')); print({k:v for k,v in d['training'].items() if k.startswith('r_')})"
python -c "import torch; ck=torch.load('runs/<out>/weights.pt',map_location='cpu',weights_only=True); print({k:v for k,v in ck['training'].items() if k.startswith('r_')})"
```

Training command examples from earlier A0/A20 runs are retained in the [progress history](audit/progress_history.md), not listed here as current jobs. For combat-specialized training, follow the current [combat plan](audit/combat_training_next_steps_2026-12-10.md).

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
