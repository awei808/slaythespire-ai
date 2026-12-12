#!/usr/bin/env bash
set -euo pipefail
cd /workspace/sts-lightspeed-toolkit
export PYTHONPATH=/workspace/sts-lightspeed-toolkit/bindings

MERGED=runs/silent_a20_next_3080ti_cards_50m_strat10m_merge_20261211
python tools/merge_combat_into_state.py \
  --train-state runs/silent_a20_next_3080ti_cards_50m/train_state.pt \
  --combat-weights runs/silent_a20_combat_cards_46m_strat_cont10m/best.pt \
  --out "$MERGED"

python examples/silent_a20/eval.py \
  --weights runs/silent_a20_next_3080ti_cards_50m/weights.pt \
  --name baseline46m_B1k --ascensions 20 --modes greedy \
  --seed-file ../data/sts_human/fullrun_seeds_train_1k.txt \
  --out runs/eval_B1k_46m --device cuda --chunk 100

python examples/silent_a20/eval.py \
  --weights "$MERGED/weights.pt" \
  --name strat10m_B1k --ascensions 20 --modes greedy \
  --seed-file ../data/sts_human/fullrun_seeds_train_1k.txt \
  --out runs/eval_B1k_strat10m --device cuda --chunk 100
