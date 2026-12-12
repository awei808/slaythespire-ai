#!/usr/bin/env bash
# CardFacts warm-start A/B from the 51M baseline: 2M steps with extra facts vs 2M control, then B1k.
set -uo pipefail
cd /workspace/sts-lightspeed-toolkit
export PYTHONPATH=/workspace/sts-lightspeed-toolkit/bindings
PY="${PY:-/usr/local/miniconda3/envs/py312/bin/python}"
BASE=runs/silent_a20_next_3080ti_cards_50m_hp10_5m
COMMON="--ascension 20 --eval-ascensions 0,20 --eval-every 2000000 --eval-runs 100 --save-every 1000000 --log-every 5 --modifier --bc-prior 0.02 --w-every 4 --compact --no-graphs --micro 1024 --token-budget 196608 --mem-cap 0.9 --seed 0"

train_pair() {
  name="$1"; config="$2"; init="$3"
  out="runs/$name"; mkdir -p "$out"
  echo "=== train $name (init $init) ==="
  "$PY" examples/silent_a20/train.py --out "$out" --config "$config" --init "$init" --steps 2000000 $COMMON \
    2>&1 | tee "$out/console.log"
  echo "=== train $name rc=${PIPESTATUS[0]} ==="
}

eval_pair() {
  run="$1"; name="$2"; out="$3"; mkdir -p "runs/$out"
  echo "=== eval $name ==="
  "$PY" examples/silent_a20/eval.py --weights "runs/$run/weights.pt" --name "$name" --ascensions 20 --modes greedy \
    --seed-file ../data/sts_human/fullrun_seeds_train_1k.txt --out "runs/$out" --device cuda --chunk 100 \
    2>&1 | tee "runs/$out/console.log"
}

train_pair silent_a20_hp10_51m_cardfacts_2m examples/silent_a20/config_cardfacts.json "$BASE/weights_51m_cardfacts.pt"
train_pair silent_a20_hp10_51m_control_2m examples/silent_a20/config.json "$BASE/weights_51m_best.pt"

eval_pair silent_a20_hp10_51m_cardfacts_2m cf2m_B1k eval_B1k_cf2m
eval_pair silent_a20_hp10_51m_control_2m ctrl2m_B1k eval_B1k_ctrl2m

"$PY" hybrid_b1k_summary.py runs/eval_B1k_hp10/eval_seeds.jsonl runs/eval_B1k_cf2m/eval_seeds.jsonl runs/b1k_cf2m_summary.json > runs/silent_a20_hp10_51m_cardfacts_2m/b1k_summary.txt 2>&1
"$PY" hybrid_b1k_summary.py runs/eval_B1k_hp10/eval_seeds.jsonl runs/eval_B1k_ctrl2m/eval_seeds.jsonl runs/b1k_ctrl2m_summary.json > runs/silent_a20_hp10_51m_control_2m/b1k_summary.txt 2>&1
echo ALL_DONE
