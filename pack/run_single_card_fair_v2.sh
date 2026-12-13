#!/usr/bin/env bash
# Small-cost test: corrected single-card fair course, then standard combat test (the pass4 >=42% gate).
# Run on the UCloud 3080 Ti. One GPU process at a time.
set -euo pipefail

cd /workspace/sts-lightspeed-toolkit
export PYTHONPATH="$PWD/bindings:${PYTHONPATH:-}"

PY=/usr/local/miniconda3/envs/py312/bin/python
DATA=/workspace/data/sts_human/synthetic_single_card_relic_fair_v2.jsonl
MIX=/workspace/data/sts_human/combat_cards_46m_mix.jsonl
SPLIT=/workspace/data/sts_human/combat_cards_46m_split.json
BASE=runs/v2_fair_mix_15m/weights.pt
OUT=runs/v2_single_card_fair_v2_2m

echo "=== TRAIN corrected single-card $(date -u '+%F %T') ==="
"$PY" examples/silent_a20/train_combat.py \
  --data "$DATA" \
  --load "$BASE" \
  --out "$OUT" \
  --steps 2000000 --n-envs 2048 --rollout 64 --micro 1024 --token-budget 98304 \
  --seed-copies 4 --lr 1e-4 --hp-margin 4 --potion-weight 0.2 --seed 20261213 \
  --eval-every 250000 --save-every 500000 \
  > "${OUT}.log" 2>&1

for ck in best weights; do
  if [ ! -f "${OUT}/${ck}.pt" ]; then
    echo "SKIP missing ${OUT}/${ck}.pt"
    continue
  fi
  echo "=== STANDARD TEST ${ck} $(date -u '+%F %T') ==="
  "$PY" examples/silent_a20/train_combat.py \
    --data "$MIX" --split-json "$SPLIT" \
    --load "${OUT}/${ck}.pt" \
    --out "runs/v2_single_card_fair_v2_standard_${ck}" \
    --eval-only --device cuda \
    > "runs/v2_single_card_fair_v2_standard_${ck}.log" 2>&1
  tail -3 "runs/v2_single_card_fair_v2_standard_${ck}.log"
done

echo "=== DONE $(date -u '+%F %T') ==="
