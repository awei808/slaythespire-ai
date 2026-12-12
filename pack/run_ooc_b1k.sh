#!/usr/bin/env bash
# Step 2B.1: out-of-combat campfire / card-prior A/B on B1k, same 46M weights and seeds as eval_B1k_46m.
set -uo pipefail
cd /workspace/sts-lightspeed-toolkit
export PYTHONPATH=/workspace/sts-lightspeed-toolkit/bindings
PY="${PY:-/usr/local/miniconda3/envs/py312/bin/python}"
W=runs/silent_a20_next_3080ti_cards_50m/weights.pt
SEEDS=../data/sts_human/fullrun_seeds_train_1k.txt

run() {
  name=$1
  shift
  out="runs/eval_B1k_$name"
  mkdir -p "$out"
  echo "=== $name $* ==="
  "$PY" examples/silent_a20/eval.py --weights "$W" --name "${name}_B1k" --ascensions 20 --modes greedy \
    --seed-file "$SEEDS" --out "$out" --device cuda --chunk 100 "$@" 2>&1 | tee "$out/console.log"
  echo "=== $name rc=$? ==="
}

run ooc50 --ooc-hp 0.5 --ooc-no-cards
run ooc35 --ooc-hp 0.35 --ooc-no-cards
run ooc35cards --ooc-hp 0.35
echo ALL_DONE
