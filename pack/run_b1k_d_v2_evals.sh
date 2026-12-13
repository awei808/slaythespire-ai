#!/usr/bin/env bash
set -euo pipefail
cd /workspace/sts-lightspeed-toolkit
export PYTHONPATH="$PWD/bindings:${PYTHONPATH:-}"
PY=/usr/local/miniconda3/envs/py312/bin/python
B1K=/workspace/data/sts_human/fullrun_seeds_train_1k.txt
D=/workspace/data/sts_human/fullrun_seeds_heldout.txt
while ! grep -q '=== DONE' runs/lowdamage_labels_run.log 2>/dev/null; do sleep 20; done
for spec in "v2_40m:runs/silent_a20_v2_100m/weights.pt" "reward2_stage2:runs/v2_reward2_a20_20m/weights.pt"; do
  name="${spec%%:*}"; w="${spec##*:}"
  for set in "B1k:$B1K" "D:$D"; do
    sname="${set%%:*}"; sf="${set##*:}"
    echo "=== EVAL $name $sname $(date -u '+%F %T') ==="
    "$PY" examples/silent_a20/eval.py --weights "$w" --ascensions 20 --modes greedy \
      --seed-file "$sf" --chunk 100 --out "runs/eval_${sname}_${name}" --name "$name" \
      > "runs/eval_${sname}_${name}.log" 2>&1
    tail -2 "runs/eval_${sname}_${name}.log"
  done
done
echo "=== EVALS DONE $(date -u '+%F %T') ==="
