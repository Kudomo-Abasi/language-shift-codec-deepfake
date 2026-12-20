#!/usr/bin/env bash
# Secondaries at a reduced eval cap: LCNN on MPS is ~25x slower than MelCNN,
# so 200 utterances/cell keeps the directional replication feasible (and is
# recorded as a deviation in results/recompute/README.md).
set -u
cd "$(dirname "$0")/../.."
mkdir -p results/recompute/scores logs

run() {
  local out="results/recompute/scores/$1"; shift
  if [ -s "$out" ]; then echo "skip $out"; return; fi
  echo "=== $(date +%H:%M:%S) $out"
  python3 -u scripts/recompute/score_dump.py --out "$out" --eval-cap 200 "$@" \
    >> "logs/recompute_$(basename "$out" .json).log" 2>&1 \
    && echo "ok $out" || echo "FAIL $out"
}

for s in 0 1 2; do
  run lcnn_tiny_s$s.json --model lcnn --checkpoint results/pilot/lcnn/g711_alaw/train_lcnn_s$s/best.pt --seed $s --codecs g711_alaw
done
run aasist_tiny_s1.json --model aasist --checkpoint results/pilot/train/best.pt --seed 1 --codecs g711_alaw
echo "=== secondaries done $(date +%H:%M:%S)"
