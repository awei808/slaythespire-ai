#!/usr/bin/env bash
set -euo pipefail
cd /workspace/sts-lightspeed-toolkit
export PYTHONPATH="$PWD/bindings:${PYTHONPATH:-}"
PY=/usr/local/miniconda3/envs/py312/bin/python
DATA=/workspace/data/sts_human/combat_cards_46m_mix.jsonl
SPLIT=/workspace/data/sts_human/combat_cards_46m_split.json
for n in v31_control_s1 v31_control_s2; do
  for ck in best weights; do
    if [ -f "runs/$n/$ck.pt" ]; then
      echo "=== EVAL $n $ck margin0 $(date -u +%T) ==="
      "$PY" examples/silent_a20/train_combat.py --data "$DATA" --split-json "$SPLIT" \
        --load "runs/$n/$ck.pt" --out "runs/${n}_m0_$ck" --eval-only --device cuda \
        --hp-margin 0 > "runs/${n}_m0_$ck.log" 2>&1
      tail -n 1 "runs/${n}_m0_$ck.log"
    fi
  done
done
echo "=== M0 EVAL DONE $(date -u +%T) ==="
