#!/usr/bin/env bash
set -u
cd /workspace/sts-lightspeed-toolkit
PYTHONPATH=/workspace/sts-lightspeed-toolkit/bindings \
python examples/silent_a20/train_combat.py \
  --data /workspace/data/sts_human/combat_cards_46m_mix.jsonl \
  --split-json /workspace/data/sts_human/combat_cards_46m_split.json \
  --load runs/silent_a20_combat_cards_46m_strat_cont5m/best.pt \
  --out runs/silent_a20_combat_cards_46m_strat_cont10m \
  --steps 5000000 --n-envs 2048 --rollout 64 --micro 1024 --token-budget 98304 \
  --seed-copies 2 --lr 1e-4 --hp-margin 4 --potion-weight 0.2 \
  --seed 20261214 --stratify act_room \
  --eval-every 500000 --save-every 1000000 \
  --patience 4 --min-delta 0.0005 --min-steps 2000000
