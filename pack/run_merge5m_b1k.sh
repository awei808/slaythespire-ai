#!/usr/bin/env bash
set -euo pipefail
while pgrep -f 'examples/silent_a20/train.py' >/dev/null; do sleep 10; done
cd /workspace/sts-lightspeed-toolkit
PYTHONPATH=/workspace/sts-lightspeed-toolkit/bindings \
python examples/silent_a20/eval.py \
  --weights runs/silent_a20_next_3080ti_cards_50m_strat10m_merge5m_20261211/weights.pt \
  --name merged5m_B1k --ascensions 20 --modes greedy \
  --seed-file ../data/sts_human/fullrun_seeds_train_1k.txt \
  --out runs/eval_B1k_merged5m --device cuda --chunk 100
