#!/usr/bin/env bash
set -euo pipefail
cd /workspace/sts-lightspeed-toolkit
SRC=runs/silent_a20_next_3080ti_cards_50m_strat10m_merge_20261211
OUT=runs/silent_a20_next_3080ti_cards_50m_strat10m_merge5m_20261211
mkdir -p "$OUT"
cp "$SRC/train_state.pt" "$OUT/train_state.pt"
cp "$SRC/weights.pt" "$OUT/weights.pt"
PYTHONPATH=/workspace/sts-lightspeed-toolkit/bindings \
python examples/silent_a20/train.py \
  --out "$OUT" --resume --steps 51006272 \
  --compact --no-graphs --token-budget 196608 --mem-cap 0.9 \
  --eval-every 2000000 --eval-runs 100 --save-every 1000000 \
  --bc-prior 0.02 --w-every 4 --modifier --ascension 20 --eval-ascensions 0,20 \
  --log-every 5
