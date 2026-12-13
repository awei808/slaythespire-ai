#!/usr/bin/env bash
# Card-teacher phase 1: human card-BC soft-prior beta sweep on the UCloud 3080 Ti.
# Sequential runs; one GPU training at a time. Init: Reward2 Stage 2 (A20 13.89).
set -euo pipefail

cd /workspace/sts-lightspeed-toolkit
export PYTHONPATH="$PWD/bindings:${PYTHONPATH:-}"

PY=/usr/local/miniconda3/envs/py312/bin/python
SEEDS=/workspace/data/sts_human/fullrun_seeds_heldout_300.txt
head -300 /workspace/data/sts_human/fullrun_seeds_heldout.txt > "$SEEDS"

TARGETS="Footwork|Well-Laid Plans|Catalyst|Backflip|Acrobatics|Prepared|Tools of the Trade|Burst|Tactician|Grand Finale"

for b in 0.1 0.3 1.0; do
  out="runs/v2_cardteacher_b${b}_2m"
  if [ -e "$out/log.jsonl" ]; then
    echo "SKIP $out (already exists)"
    continue
  fi

  echo "=== TRAIN beta $b $(date -u '+%F %T') ==="
  "$PY" examples/silent_a20/train.py \
    --out "$out" \
    --config examples/silent_a20/config_v2_reward2.json \
    --init runs/v2_reward2_a20_20m/weights.pt \
    --steps 2000000 \
    --save-every 1000000 \
    --milestone-every 1048576 \
    --eval-every 1000000 \
    --eval-runs 100 \
    --eval-ascensions 0,20 \
    --bc-prior "$b" \
    --w-every 4 \
    --compact --no-graphs \
    --micro 1024 --token-budget 196608 --mem-cap 0.9 \
    --log-every 5 \
    > "${out}.log" 2>&1

  echo "=== EVAL beta $b 300 D seeds $(date -u '+%F %T') ==="
  "$PY" examples/silent_a20/eval.py \
    --weights "${out}/weights.pt" \
    --ascensions 20 \
    --modes greedy \
    --seed-file "$SEEDS" \
    --chunk 100 \
    --episodes-out "${out}_behavior/episodes.jsonl" \
    --out "${out}_behavior" \
    --name "cardteacher_b${b}" \
    --step 2000000 \
    > "${out}_behavior.log" 2>&1

  "$PY" - "$out" <<'PY'
import collections, json, sys
out = sys.argv[1]
targets = ["Footwork", "Well-Laid Plans", "Catalyst", "Backflip", "Acrobatics",
           "Prepared", "Tools of the Trade", "Burst", "Tactician", "Grand Finale"]
offers = collections.Counter()
picked = collections.Counter()
runs = 0
floors = []
skip_screens = 0
screens = 0
upgrades = []
for line in open(f"{out}_behavior/episodes.jsonl", encoding="utf-8"):
    e = json.loads(line)
    runs += 1
    floors.append(float(e.get("floor", 0)))
    upgrades.append(float(e.get("upgrades", 0)))
    for o in e.get("card_offers") or ():
        screens += 1
        pick = o.get("picked")
        if pick is None:
            skip_screens += 1
        for name in o.get("cards") or ():
            offers[name] += 1
            if name == pick:
                picked[name] += 1
print(f"RUNS {runs} MEAN_FLOOR {sum(floors)/max(1,len(floors)):.2f} "
      f"SKIP {skip_screens}/{screens} = {(skip_screens/screens if screens else 0):.4f} "
      f"UPGRADES {sum(upgrades)/max(1,len(upgrades)):.3f}")
for t in targets:
    n = offers[t]
    print(f"PICK {t} {picked[t]}/{n} = {(picked[t]/n if n else 0):.4f}")
PY
done

echo "=== SWEEP DONE $(date -u '+%F %T') ==="
