#!/usr/bin/env bash
# Card-teacher phase 2: collect card-reward screens, label with the human BC card model, distill with --select-bc.
# Run on the UCloud 3080 Ti after the beta sweep. One GPU process at a time.
set -euo pipefail

cd /workspace/sts-lightspeed-toolkit
export PYTHONPATH="$PWD/bindings:${PYTHONPATH:-}"

PY=/usr/local/miniconda3/envs/py312/bin/python
DATA=runs/card_select_teacher_2k
INIT=runs/v2_reward2_a20_20m/weights.pt
OUT=runs/v2_cardteacher_distill_2m
SEEDS=/workspace/data/sts_human/fullrun_seeds_heldout_300.txt
head -300 /workspace/data/sts_human/fullrun_seeds_heldout.txt > "$SEEDS"

if [ ! -f "$DATA/select_states.npz" ]; then
  echo "=== COLLECT $(date -u '+%F %T') ==="
  "$PY" tools/collect_card_teacher.py \
    --weights "runs/v2_reward2_a20_20m/weights.pt,runs/v2_cardteacher_b0.1_2m/weights.pt" \
    --seed-file /workspace/data/sts_human/fullrun_seeds_heldout.txt \
    --seeds 1000 --n-envs 256 --max-screens 20000 \
    --out "$DATA" \
    > "$DATA.log" 2>&1
  echo "collect done: $(tail -2 "$DATA.log" | tr '\n' ' ')"
fi

if [ -e "$OUT/log.jsonl" ]; then
  echo "SKIP train: $OUT already exists"
else
  echo "=== TRAIN distill $(date -u '+%F %T') ==="
  "$PY" examples/silent_a20/train.py \
    --out "$OUT" \
    --config examples/silent_a20/config_v2_reward2.json \
    --init "$INIT" \
    --steps 2000000 \
    --save-every 1000000 \
    --milestone-every 1048576 \
    --eval-every 1000000 \
    --eval-runs 100 \
    --eval-ascensions 0,20 \
    --bc-prior 0.02 \
    --w-every 4 \
    --compact --no-graphs \
    --micro 1024 --token-budget 196608 --mem-cap 0.9 \
    --select-data "$DATA" --select-every 1 --select-batch 256 --select-lr 3e-4 --select-bc 0.1 \
    --log-every 5 \
    > "${OUT}.log" 2>&1
fi

echo "=== EVAL distill 300 D seeds $(date -u '+%F %T') ==="
"$PY" examples/silent_a20/eval.py \
  --weights "${OUT}/weights.pt" \
  --ascensions 20 --modes greedy \
  --seed-file "$SEEDS" --chunk 100 \
  --episodes-out "${OUT}_behavior/episodes.jsonl" \
  --out "${OUT}_behavior" --name cardteacher_distill --step 2000000 \
  > "${OUT}_behavior.log" 2>&1

"$PY" tools/card_teacher_report.py "${OUT}_behavior/episodes.jsonl"
echo "=== DISTILL DONE $(date -u '+%F %T') ==="
