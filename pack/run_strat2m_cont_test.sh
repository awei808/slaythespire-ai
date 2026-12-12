#!/usr/bin/env bash
set -u
while kill -0 363170 2>/dev/null; do sleep 5; done
cd /workspace/sts-lightspeed-toolkit
PYTHONPATH=/workspace/sts-lightspeed-toolkit/bindings \
python examples/silent_a20/train_combat.py \
  --data /workspace/data/sts_human/combat_cards_46m_mix.jsonl \
  --split-json /workspace/data/sts_human/combat_cards_46m_split.json \
  --load runs/silent_a20_combat_cards_46m_strat2m_cont/best.pt \
  --out runs/silent_a20_combat_cards_46m_strat2m_cont_eval \
  --eval-only --device cuda
