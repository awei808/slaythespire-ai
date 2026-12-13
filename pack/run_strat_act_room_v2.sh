#!/usr/bin/env bash
# Day-2 stratified course: standard mix train with act x room oversampling, init v2_fair_mix_15m.
# Gate: standard combat test pass4 >= 42%.
set -euo pipefail

cd /workspace/sts-lightspeed-toolkit
export PYTHONPATH="$PWD/bindings:${PYTHONPATH:-}"

PY=/usr/local/miniconda3/envs/py312/bin/python
MIX=/workspace/data/sts_human/combat_cards_46m_mix.jsonl
SPLIT=/workspace/data/sts_human/combat_cards_46m_split.json
BASE=runs/v2_fair_mix_15m/weights.pt
OUT=runs/v2_strat_act_room_2m

echo "=== TRAIN stratified act_room $(date -u '+%F %T') ==="
"$PY" examples/silent_a20/train_combat.py \
  --data "$MIX" \
  --split-json "$SPLIT" \
  --load "$BASE" \
  --out "$OUT" \
  --steps 2000000 --n-envs 2048 --rollout 64 --micro 1024 --token-budget 98304 \
  --seed-copies 2 --lr 1e-4 --hp-margin 4 --potion-weight 0.2 --seed 20261213 \
  --stratify act_room \
  --eval-every 500000 --save-every 500000 \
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
    --out "runs/v2_strat_act_room_2m_test_${ck}" \
    --eval-only --device cuda \
    > "runs/v2_strat_act_room_2m_test_${ck}.log" 2>&1
  tail -3 "runs/v2_strat_act_room_2m_test_${ck}.log"
done

echo "=== DONE $(date -u '+%F %T') ==="
