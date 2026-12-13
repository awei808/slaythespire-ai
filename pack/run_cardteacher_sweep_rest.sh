#!/usr/bin/env bash
# Card-teacher phase 1 (rest): beta 0.3 and 1.0, after the beta 0.1 analyzer crash.
set -euo pipefail

cd /workspace/sts-lightspeed-toolkit
export PYTHONPATH="$PWD/bindings:${PYTHONPATH:-}"

PY=/usr/local/miniconda3/envs/py312/bin/python
SEEDS=/workspace/data/sts_human/fullrun_seeds_heldout_300.txt
head -300 /workspace/data/sts_human/fullrun_seeds_heldout.txt > "$SEEDS"

for b in 0.3 1.0; do
  out="runs/v2_cardteacher_b${b}_2m"
  if [ ! -e "$out/log.jsonl" ]; then
    echo "=== TRAIN beta $b $(date -u '+%F %T') ==="
    "$PY" examples/silent_a20/train.py \
      --out "$out" \
      --config examples/silent_a20/config_v2_reward2.json \
      --init runs/v2_reward2_a20_20m/weights.pt \
      --steps 2000000 --save-every 1000000 --milestone-every 1048576 \
      --eval-every 1000000 --eval-runs 100 --eval-ascensions 0,20 \
      --bc-prior "$b" --w-every 4 --compact --no-graphs \
      --micro 1024 --token-budget 196608 --mem-cap 0.9 --log-every 5 \
      > "${out}.log" 2>&1
  fi

  if [ ! -f "${out}_behavior/episodes.jsonl" ]; then
    echo "=== EVAL beta $b 300 D seeds $(date -u '+%F %T') ==="
    "$PY" examples/silent_a20/eval.py \
      --weights "${out}/weights.pt" --ascensions 20 --modes greedy \
      --seed-file "$SEEDS" --chunk 100 \
      --episodes-out "${out}_behavior/episodes.jsonl" \
      --out "${out}_behavior" --name "cardteacher_b${b}" --step 2000000 \
      > "${out}_behavior.log" 2>&1
  fi

  echo "=== REPORT beta $b $(date -u '+%F %T') ==="
  "$PY" tools/card_teacher_report.py "${out}_behavior/episodes.jsonl"
done

echo "=== REST SWEEP DONE $(date -u '+%F %T') ==="
