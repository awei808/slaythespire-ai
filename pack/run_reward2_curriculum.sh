#!/usr/bin/env bash
# v2 reward2 curriculum: 10M eased A20 (modifier 40%) then 20M vanilla A20, both initialized from the v2 40M model.
# Reward changes vs config_v2.json: r_cards 0.004 -> 0.008, r_cards_need_progress true -> false, r_heal_scale 0.5 -> 0.
set -euo pipefail
cd /workspace/sts-lightspeed-toolkit
PY=/usr/local/miniconda3/envs/py312/bin/python
export PYTHONPATH=bindings:examples/silent_a20
COMMON="--config examples/silent_a20/config_v2_reward2.json --save-every 5000000 --milestone-every 5242880 --eval-runs 100 --eval-ascensions 0,20 --bc-prior 0.02 --w-every 4 --compact --no-graphs --micro 1024 --token-budget 196608 --mem-cap 0.9 --select-data runs/card_select_dataset_51m_200 --select-every 4 --select-batch 64 --select-lr 3e-4 --log-every 5"

mkdir -p runs/v2_reward2_mod_10m
cat > runs/v2_reward2_mod_10m/VARIANT.json <<'EOF'
{
 "variant": "v2_reward2_mod_10m",
 "base_model": "runs/silent_a20_v2_100m/weights.pt (step 40,370,176)",
 "config": "examples/silent_a20/config_v2_reward2.json",
 "reward_changes": {"r_cards": 0.008, "r_cards_need_progress": false, "r_heal_scale": 0.0},
 "curriculum": "stage 1/2: 10M A20 with --modifier (40% runs at enemy 5/6)",
 "note": "v2 architecture; continue from the early-stopped v2 40M model"
}
EOF
echo "=== stage 1: modifier A20, 10M ==="
$PY examples/silent_a20/train.py --out runs/v2_reward2_mod_10m \
  --init runs/silent_a20_v2_100m/weights.pt --steps 10000000 --eval-every 2500000 --modifier $COMMON

mkdir -p runs/v2_reward2_a20_20m
cat > runs/v2_reward2_a20_20m/VARIANT.json <<'EOF'
{
 "variant": "v2_reward2_a20_20m",
 "base_model": "runs/v2_reward2_mod_10m/weights.pt",
 "config": "examples/silent_a20/config_v2_reward2.json",
 "reward_changes": {"r_cards": 0.008, "r_cards_need_progress": false, "r_heal_scale": 0.0},
 "curriculum": "stage 2/2: 20M vanilla A20 (no modifier), initialized from stage 1",
 "note": "v2 architecture; the real-A20 stage of the reward2 curriculum"
}
EOF
echo "=== stage 2: vanilla A20, 20M ==="
$PY examples/silent_a20/train.py --out runs/v2_reward2_a20_20m \
  --init runs/v2_reward2_mod_10m/weights.pt --steps 20000000 --eval-every 5000000 $COMMON
echo "=== curriculum done ==="
