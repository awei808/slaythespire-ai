#!/usr/bin/env bash
# HP-pricing A/B: resume the 46M run for 5M steps with r_hp_by_act [1.0,0.4,0.15,0.05], then B1k + D evals.
set -uo pipefail
cd /workspace/sts-lightspeed-toolkit
export PYTHONPATH=/workspace/sts-lightspeed-toolkit/bindings
PY="${PY:-/usr/local/miniconda3/envs/py312/bin/python}"
BASE=runs/silent_a20_next_3080ti_cards_50m
OUT=runs/silent_a20_next_3080ti_cards_50m_hp10_5m
B=../data/sts_human/fullrun_seeds_train_1k.txt
D=../data/sts_human/fullrun_seeds_heldout.txt

mkdir -p "$OUT"
cp -f "$BASE/train_state.pt" "$OUT/train_state.pt"
cat > "$OUT/VARIANT.json" <<'JSON'
{
 "variant": "hp10",
 "base_run": "runs/silent_a20_next_3080ti_cards_50m",
 "base_step": 46006272,
 "config": "examples/silent_a20/config_hp10.json",
 "changed": {"r_hp_by_act": [1.0, 0.4, 0.15, 0.05]},
 "unchanged": {"r_human_hp": 0.2, "r_heal_scale": 0.5, "r_cards": 0.004, "bc_prior": 0.02},
 "hypothesis": "act1 HP is underpriced: 1 HP = 0.4/70 = 0.0057 reward, one floor = 0.1. Raising act1 to 1.0 should buy less damage taken per fight.",
 "gate": "B1k paired floor delta > 0 with 95% CI > 0 and no act1-death increase; then D 1599 paired confirm."
}
JSON

echo "=== training hp10 5M from 46,006,272 ==="
"$PY" examples/silent_a20/train.py \
  --out "$OUT" --config examples/silent_a20/config_hp10.json \
  --resume --steps 51006272 \
  --ascension 20 --eval-ascensions 0,20 --eval-every 5000000 --eval-runs 100 \
  --save-every 1000000 --log-every 5 \
  --modifier --bc-prior 0.02 --w-every 4 --compact --no-graphs --micro 1024 \
  --token-budget 196608 --mem-cap 0.9 2>&1 | tee "$OUT/console.log"
rc=${PIPESTATUS[0]}
echo "TRAIN_RC=$rc"
if [ "$rc" -ne 0 ]; then echo TRAIN_FAILED; exit 1; fi

"$PY" - <<'EOF'
import torch
ck = torch.load('runs/silent_a20_next_3080ti_cards_50m_hp10_5m/weights.pt', map_location='cpu', weights_only=True)
t = ck.get('training', {})
print('FINAL_STEP', ck.get('steps', ck.get('step')), 'r_hp_by_act', t.get('r_hp_by_act'), 'r_human_hp', t.get('r_human_hp'))
assert list(t.get('r_hp_by_act')) == [1.0, 0.4, 0.15, 0.05], 'config not applied'
EOF
if [ "$?" -ne 0 ]; then echo CONFIG_CHECK_FAILED; exit 1; fi

echo "=== eval B1k hp10 ==="
mkdir -p runs/eval_B1k_hp10
"$PY" examples/silent_a20/eval.py --weights "$OUT/weights.pt" --name hp10_B1k --ascensions 20 --modes greedy \
  --seed-file "$B" --out runs/eval_B1k_hp10 --device cuda --chunk 100 2>&1 | tee runs/eval_B1k_hp10/console.log

echo "=== eval D baseline 46M ==="
mkdir -p runs/eval_D_46m
"$PY" examples/silent_a20/eval.py --weights "$BASE/weights.pt" --name base46m_D --ascensions 20 --modes greedy \
  --seed-file "$D" --out runs/eval_D_46m --device cuda --chunk 100 2>&1 | tee runs/eval_D_46m/console.log

echo "=== eval D hp10 ==="
mkdir -p runs/eval_D_hp10
"$PY" examples/silent_a20/eval.py --weights "$OUT/weights.pt" --name hp10_D --ascensions 20 --modes greedy \
  --seed-file "$D" --out runs/eval_D_hp10 --device cuda --chunk 100 2>&1 | tee runs/eval_D_hp10/console.log

"$PY" hybrid_b1k_summary.py runs/eval_B1k_46m/eval_seeds.jsonl runs/eval_B1k_hp10/eval_seeds.jsonl runs/b1k_hp10_summary.json > "$OUT/b1k_summary.txt" 2>&1
"$PY" hybrid_b1k_summary.py runs/eval_D_46m/eval_seeds.jsonl runs/eval_D_hp10/eval_seeds.jsonl runs/d_hp10_summary.json > "$OUT/d_summary.txt" 2>&1
echo ALL_DONE
