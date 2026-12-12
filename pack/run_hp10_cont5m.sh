#!/usr/bin/env bash
# hp10 continuation: resume the hp10 run at 51,118,080 for another 5M steps, then B1k + D.
# Baseline D already exists at runs/eval_D_46m (same 46M weights, same seeds).
set -uo pipefail
cd /workspace/sts-lightspeed-toolkit
export PYTHONPATH=/workspace/sts-lightspeed-toolkit/bindings
PY="${PY:-/usr/local/miniconda3/envs/py312/bin/python}"
BASE=runs/silent_a20_next_3080ti_cards_50m
OUT=runs/silent_a20_next_3080ti_cards_50m_hp10_5m
B=../data/sts_human/fullrun_seeds_train_1k.txt
D=../data/sts_human/fullrun_seeds_heldout.txt

test -f "$OUT/train_state.pt" || { echo "missing $OUT/train_state.pt"; exit 1; }
test -f runs/eval_D_46m/eval_seeds.jsonl || { echo "missing D baseline"; exit 1; }
cat > "$OUT/VARIANT_CONT5M.json" <<'JSON'
{
 "stage": "cont5m",
 "resume_step": 51118080,
 "target_step": 56118080,
 "config": "examples/silent_a20/config_hp10.json",
 "changed_from_46m": {"r_hp_by_act": [1.0, 0.4, 0.15, 0.05]},
 "decision_rule": "If hp10 at ~56M still does not beat the 46M baseline on B1k and D, treat the remaining HP loss as dominated by out-of-combat play (draft, events, shops, upgrades) rather than in-fight combat, and change approach. Evidence chain already in hand: combat-specialist hybrid -0.369 floors; HP 5M +0.627 B1k / +0.837 D while per-fight damage stayed flat (act1 elite 25.2, boss 38.6 HP)."
}
JSON

echo "=== resume hp10 5M more (51,118,080 -> 56,118,080) ==="
"$PY" examples/silent_a20/train.py \
  --out "$OUT" --config examples/silent_a20/config_hp10.json \
  --resume --steps 56118080 \
  --ascension 20 --eval-ascensions 0,20 --eval-every 2500000 --eval-runs 100 \
  --save-every 1000000 --log-every 5 \
  --modifier --bc-prior 0.02 --w-every 4 --compact --no-graphs --micro 1024 \
  --token-budget 196608 --mem-cap 0.9 2>&1 | tee "$OUT/console_cont5m.log"
rc=${PIPESTATUS[0]}
echo "TRAIN_RC=$rc"
if [ "$rc" -ne 0 ]; then echo TRAIN_FAILED; exit 1; fi

"$PY" - <<'EOF'
import torch
ck = torch.load('runs/silent_a20_next_3080ti_cards_50m_hp10_5m/weights.pt', map_location='cpu', weights_only=True)
t = ck.get('training', {})
print('FINAL_STEP', ck.get('steps', ck.get('step')), 'r_hp_by_act', t.get('r_hp_by_act'))
assert list(t.get('r_hp_by_act')) == [1.0, 0.4, 0.15, 0.05], 'config not applied'
EOF
if [ "$?" -ne 0 ]; then echo CONFIG_CHECK_FAILED; exit 1; fi

echo "=== eval B1k hp10 @56M ==="
mkdir -p runs/eval_B1k_hp10_10m
"$PY" examples/silent_a20/eval.py --weights "$OUT/weights.pt" --name hp10_10m_B1k --ascensions 20 --modes greedy \
  --seed-file "$B" --out runs/eval_B1k_hp10_10m --device cuda --chunk 100 2>&1 | tee runs/eval_B1k_hp10_10m/console.log

echo "=== eval D hp10 @56M ==="
mkdir -p runs/eval_D_hp10_10m
"$PY" examples/silent_a20/eval.py --weights "$OUT/weights.pt" --name hp10_10m_D --ascensions 20 --modes greedy \
  --seed-file "$D" --out runs/eval_D_hp10_10m --device cuda --chunk 100 2>&1 | tee runs/eval_D_hp10_10m/console.log

"$PY" hybrid_b1k_summary.py runs/eval_B1k_46m/eval_seeds.jsonl runs/eval_B1k_hp10_10m/eval_seeds.jsonl runs/b1k_hp10_10m_summary.json > "$OUT/b1k_cont5m_summary.txt" 2>&1
"$PY" hybrid_b1k_summary.py runs/eval_D_46m/eval_seeds.jsonl runs/eval_D_hp10_10m/eval_seeds.jsonl runs/d_hp10_10m_summary.json > "$OUT/d_cont5m_summary.txt" 2>&1
echo ALL_DONE
