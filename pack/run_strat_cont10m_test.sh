#!/usr/bin/env bash
set -u
while pgrep -f 'examples/silent_a20/train_combat.py' >/dev/null; do sleep 10; done
cd /workspace/sts-lightspeed-toolkit
PYTHONPATH=/workspace/sts-lightspeed-toolkit/bindings \
python examples/silent_a20/train_combat.py \
  --data /workspace/data/sts_human/combat_cards_46m_mix.jsonl \
  --split-json /workspace/data/sts_human/combat_cards_46m_split.json \
  --load runs/silent_a20_combat_cards_46m_strat_cont10m/best.pt \
  --out runs/silent_a20_combat_cards_46m_strat_cont10m_eval \
  --eval-only --device cuda
