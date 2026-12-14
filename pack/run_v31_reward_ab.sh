#!/usr/bin/env bash
# v3.1 reward A/B: control (current reward) vs min-loss shaping.
# The control s1 run is started separately; this script waits for it, tests it, then runs the remaining arms.
set -euo pipefail
cd /workspace/sts-lightspeed-toolkit
export PYTHONPATH="$PWD/bindings:${PYTHONPATH:-}"
PY=/usr/local/miniconda3/envs/py312/bin/python
DATA=/workspace/data/sts_human/combat_v31_mix.jsonl
SPLIT=/workspace/data/sts_human/combat_v31_split.json
TEST_DATA=/workspace/data/sts_human/combat_cards_46m_mix.jsonl
TEST_SPLIT=/workspace/data/sts_human/combat_cards_46m_split.json
BASE=runs/v2_archive_10m/best.pt

train() {
  local name=$1 seed=$2; shift 2
  echo "=== TRAIN $name seed=$seed $(date -u +%T) ==="
  "$PY" examples/silent_a20/train_combat.py \
    --data "$DATA" --split-json "$SPLIT" --load "$BASE" --out "runs/$name" \
    --steps 1500000 --n-envs 2048 --rollout 64 --micro 1024 --token-budget 98304 \
    --seed-copies 1 --lr 3e-5 --potion-weight 0.2 --seed "$seed" \
    --eval-every 500000 --save-every 500000 "$@" > "runs/$name.log" 2>&1
}

test_run() {
  local name=$1
  for ck in best weights; do
    if [ -f "runs/$name/$ck.pt" ]; then
      echo "=== TEST $name $ck $(date -u +%T) ==="
      "$PY" examples/silent_a20/train_combat.py \
        --data "$TEST_DATA" --split-json "$TEST_SPLIT" --load "runs/$name/$ck.pt" \
        --out "runs/${name}_test_$ck" --eval-only --device cuda > "runs/${name}_test_$ck.log" 2>&1
      tail -n 1 "runs/${name}_test_$ck.log"
    fi
  done
}

echo "=== WAIT for running control s1 $(date -u +%T) ==="
while pgrep -f "^$PY examples/silent_a20/train_combat.py" >/dev/null; do sleep 20; done

test_run v31_control_s1
train v31_control_s2 20261215 --hp-margin 4 --cost-weight 1 --hp-penalty 1
test_run v31_control_s2
train v31_treat_s1 20261214 --hp-margin 0 --cost-weight 3 --hp-penalty 5
test_run v31_treat_s1
train v31_treat_s2 20261215 --hp-margin 0 --cost-weight 3 --hp-penalty 5
test_run v31_treat_s2
echo "=== A/B DONE $(date -u +%T) ==="
