#!/usr/bin/env bash
# Large v2 combat mix from the old 46M archive: 255k train rows (human 2x + old AI train + fair 64).
# Stage A 10M source-stratified (human 30 / AI 65 / fair 5), Stage B 2M act_room.
set -euo pipefail

cd /workspace/sts-lightspeed-toolkit
export PYTHONPATH="$PWD/bindings:${PYTHONPATH:-}"

PY=/usr/local/miniconda3/envs/py312/bin/python
DATA=/workspace/data/sts_human/combat_v2_archive.jsonl
SPLIT=/workspace/data/sts_human/combat_v2_archive_split.json
MIX=/workspace/data/sts_human/combat_cards_46m_mix.jsonl
MIXSPLIT=/workspace/data/sts_human/combat_cards_46m_split.json
BASE=runs/v2_fair_mix_15m/weights.pt
OUT=runs/v2_archive_10m
STOUT=runs/v2_archive_10m_strat2m

echo "=== STAGE A 10M source-stratified $(date -u '+%F %T') ==="
"$PY" examples/silent_a20/train_combat.py \
  --data "$DATA" --split-json "$SPLIT" \
  --load "$BASE" --out "$OUT" \
  --steps 10000000 --n-envs 2048 --rollout 64 --micro 1024 --token-budget 98304 \
  --seed-copies 1 --lr 1e-4 --hp-margin 4 --potion-weight 0.2 --seed 20261213 \
  --stratify source --eval-every 1000000 --save-every 1000000 \
  > "${OUT}.log" 2>&1

echo "=== STAGE B 2M act_room $(date -u '+%F %T') ==="
"$PY" examples/silent_a20/train_combat.py \
  --data "$DATA" --split-json "$SPLIT" \
  --load "${OUT}/best.pt" --out "$STOUT" \
  --steps 2000000 --n-envs 2048 --rollout 64 --micro 1024 --token-budget 98304 \
  --seed-copies 1 --lr 1e-4 --hp-margin 4 --potion-weight 0.2 --seed 20261213 \
  --stratify act_room --eval-every 500000 --save-every 500000 \
  > "${STOUT}.log" 2>&1

for pair in "${OUT}:best" "${OUT}:weights" "${STOUT}:best" "${STOUT}:weights"; do
  run="${pair%%:*}"; ck="${pair##*:}"
  if [ ! -f "${run}/${ck}.pt" ]; then echo "SKIP missing ${run}/${ck}.pt"; continue; fi
  echo "=== STANDARD TEST ${run}/${ck} $(date -u '+%F %T') ==="
  "$PY" examples/silent_a20/train_combat.py \
    --data "$MIX" --split-json "$MIXSPLIT" \
    --load "${run}/${ck}.pt" --out "runs/${run##*/}_test_${ck}" \
    --eval-only --device cuda \
    > "runs/${run##*/}_test_${ck}.log" 2>&1
  tail -2 "runs/${run##*/}_test_${ck}.log"
done

echo "=== DONE $(date -u '+%F %T') ==="
