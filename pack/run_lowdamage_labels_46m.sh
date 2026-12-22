#!/usr/bin/env bash
set -euo pipefail
cd /workspace/sts-lightspeed-toolkit
export PYTHONPATH="$PWD/bindings:${PYTHONPATH:-}"
PY=/usr/local/miniconda3/envs/py312/bin/python
W=runs/silent_a20_combat_cards_46m_strat2m_cont/best.pt
D=/workspace/data/sts_human/final_2020_11_30/fights_silent_a20.jsonl
echo "=== all acts 200 $(date -u '+%F %T') ==="
"$PY" examples/silent_a20/lowdamage_search.py --weights "$W" --data "$D" --scenarios 50 --max-hp-loss 5 --top-k 4 --turns 2 --out runs/lowdamage_labels_46m_strat_50.jsonl > runs/lowdamage_labels_46m_strat_50.log 2>&1
tail -2 runs/lowdamage_labels_46m_strat_50.log
echo "=== act1/2 200 $(date -u '+%F %T') ==="
"$PY" examples/silent_a20/lowdamage_search.py --weights "$W" --data "$D" --scenarios 50 --max-hp-loss 5 --max-act 2 --top-k 4 --turns 2 --out runs/lowdamage_labels_46m_strat_act12_50.jsonl > runs/lowdamage_labels_46m_strat_act12_50.log 2>&1
tail -2 runs/lowdamage_labels_46m_strat_act12_50.log
echo "=== DONE $(date -u '+%F %T') ==="
