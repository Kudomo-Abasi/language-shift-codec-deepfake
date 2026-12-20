#!/bin/bash
# Secondary detectors on the rented box, at a 30-epoch budget.
#
# These two are reported, not gating: no published ASVspoof 2019 LA EER is
# registered for them in this codebase, so the run can measure their dev/eval
# behaviour but cannot declare an instrument verdict.  Thirty epochs keeps
# them inside the rental budget without changing what they can establish.
set -u
cd "$(dirname "$0")/.."
mkdir -p results/instrument_gpu

run_one () {
  model="$1"
  echo "=== $model (30 epochs) $(date -u) ==="
  python -u -m py.instrument \
    --data data/asvspoof2019/LA --device cuda --model "$model" \
    --augment --epochs 30 --patience 10 --dev-cap 10000 \
    --batch-size 32 --workers 8 --out results/instrument_gpu
  ckpt="results/instrument_gpu/train_${model}/best.pt"
  [ -f "$ckpt" ] && python -u scripts/instrument_report.py \
    --data data/asvspoof2019/LA --device cuda --model "$model" \
    --checkpoint "$ckpt" --out "results/instrument_gpu/report_${model}.json"
}

run_one lcnn
run_one rawnet2
echo "=== SECONDARIES DONE $(date -u) ==="
