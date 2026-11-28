#!/usr/bin/env bash
# E1: chain order. Baseline pattern_root = m1_slot_s0/s1 (same defaults); variant root_pattern.
# Waits for the weight-decay round 2 chain (last run r2_twd0_wd1.6_s0) to free the GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
for _ in $(seq 1 360); do
  [ -f reports/m1/r2_twd0_wd1.6_s0.json ] && break
  sleep 10
done
for s in 0 1; do
  uv run --extra train python scripts/train_m1.py --model slot --steps 5000 \
    --order root_pattern --seed "$s" --name "e1_root_s$s" > "data/interim/runs/e1_root_s$s.log" 2>&1
done
uv run --extra train python scripts/compare_m1.py \
  --slot m1_slot_s0 m1_slot_s1 e1_root_s0 e1_root_s1 --char m1_char_s0 m1_char768_s0 \
  --out reports/m1/e1_compare.md > data/interim/runs/e1_compare.log 2>&1
echo "E1 done"
