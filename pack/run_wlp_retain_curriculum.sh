#!/usr/bin/env bash
# WLP/power RETAIN curriculum: wait for the reward2 stage-2 run, then
#   1) combat curriculum on WLP + power scenarios (v2 40M init),
#   2) 5M full-run fine-tune with the scripted RETAIN/DISCARD labels and policy BC,
#   3) a RETAIN probe.
set -euo pipefail
cd /workspace/sts-lightspeed-toolkit
PY=/usr/local/miniconda3/envs/py312/bin/python
export PYTHONPATH=bindings:examples/silent_a20

echo "waiting for reward2 stage 2 to finish..."
while pgrep -f '[v]2_reward2_a20_20m' >/dev/null; do
  sleep 60
done

echo "=== WLP/power combat curriculum (3M) ==="
mkdir -p runs/v2_wlp_combat_3m
cat > runs/v2_wlp_combat_3m/VARIANT.json <<'EOF'
{
 "variant": "v2_wlp_combat_3m",
 "base_model": "runs/silent_a20_v2_100m/weights.pt",
 "data": "data/sts_human/wlp_power_scenarios.jsonl",
 "curriculum": "WLP + 2x each Silent power (and mixed power decks) vs fair A20 monsters",
 "note": "combat curriculum for playing powers and the WLP retain screen; reward is win/HP"
}
EOF
$PY examples/silent_a20/train_combat.py \
  --load runs/silent_a20_v2_100m/weights.pt \
  --data /workspace/data/sts_human/wlp_power_scenarios.jsonl \
  --out runs/v2_wlp_combat_3m --steps 3000000 --n-envs 2048 --rollout 64 \
  --micro 1024 --token-budget 98304 --eval-every 1000000 --save-every 1000000 \
  --patience 0 --device cuda

echo "=== WLP full-run fine-tune (5M, reward2 + scripted RETAIN BC) ==="
mkdir -p runs/v2_wlp_full_5m
cat > runs/v2_wlp_full_5m/VARIANT.json <<'EOF'
{
 "variant": "v2_wlp_full_5m",
 "base_model": "runs/v2_wlp_combat_3m/weights.pt",
 "config": "examples/silent_a20/config_v2_reward2.json",
 "select_data": "runs/card_select_wlp_discard",
 "select_bc": 0.1,
 "note": "full-run fine-tune after the WLP/power combat curriculum; policy BC on scripted RETAIN/DISCARD select states"
}
EOF
$PY examples/silent_a20/train.py \
  --out runs/v2_wlp_full_5m --config examples/silent_a20/config_v2_reward2.json \
  --init runs/v2_wlp_combat_3m/weights.pt --steps 5000000 \
  --save-every 2500000 --milestone-every 2621440 --eval-every 2500000 \
  --eval-runs 100 --eval-ascensions 0,20 --bc-prior 0.02 --w-every 4 \
  --compact --no-graphs --micro 1024 --token-budget 196608 --mem-cap 0.9 \
  --select-data runs/card_select_wlp_discard --select-every 1 --select-batch 64 \
  --select-lr 3e-4 --select-bc 0.1 --log-every 5

echo "=== RETAIN probe ==="
$PY examples/silent_a20/card_select_probe.py \
  --weights runs/v2_wlp_full_5m/weights.pt --task retain --n 20 --turns 2 \
  --out runs/v2_wlp_probe.json
echo "=== WLP curriculum done ==="
