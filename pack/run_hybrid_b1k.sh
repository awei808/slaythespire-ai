#!/usr/bin/env bash
# Step 1: hybrid routing B1k. In battle the combat checkpoint decides, out of combat the 46M baseline does.
# Same seed file / greedy / chunk as runs/eval_B1k_46m, so the two files pair seed by seed.
set -euo pipefail
cd /workspace/sts-lightspeed-toolkit
export PYTHONPATH=/workspace/sts-lightspeed-toolkit/bindings
PY="${PY:-/usr/local/miniconda3/envs/py312/bin/python}"

BASE=runs/silent_a20_next_3080ti_cards_50m/weights.pt
COMBAT=runs/silent_a20_combat_cards_46m_strat_cont10m/best.pt
SEEDS=../data/sts_human/fullrun_seeds_train_1k.txt
OUT=runs/eval_B1k_hybrid_strat10m

for f in "$BASE" "$COMBAT" "$SEEDS"; do
  test -f "$f" || { echo "missing: $f" >&2; exit 1; }
done
test -f runs/eval_B1k_46m/eval_seeds.jsonl || { echo "missing baseline eval; run run_b1k_diag.sh first" >&2; exit 1; }

mkdir -p "$OUT"
"$PY" examples/silent_a20/eval.py \
  --weights "$BASE" \
  --combat-weights "$COMBAT" \
  --name hybrid_strat10m_B1k --ascensions 20 --modes greedy \
  --seed-file "$SEEDS" \
  --out "$OUT" --device cuda --chunk 100 2>&1 | tee "$OUT/console.log"
