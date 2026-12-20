#!/usr/bin/env bash
# Stage B: the retrains the advisor rows asked for, sequential on one MPS GPU.
# Every step skips when its four-cell result already exists.
set -u
cd "$(dirname "$0")/../.."
mkdir -p logs

run() {  # run <report-json> <logname> <cmd...>
  local report="$1" log="$2"; shift 2
  if [ -s "$report" ]; then echo "skip $report"; return; fi
  echo "=== $(date +%H:%M:%S) $log"
  "$@" >> "logs/$log" 2>&1 && echo "ok $report" || echo "FAIL $report"
}

# F-3: secondary gate at matched cap (3 seeds x 2 arms).
for seed in 0 1 2; do
  for arm in accent plain; do
    run "results/recompute/gate/fourcell_melcnn_g711_alaw_matched_${arm}_s${seed}.json" \
      "stageb_gate_${arm}_s${seed}.log" \
      python3 -u scripts/recompute/matched_cap_gate.py --arm "$arm" --seed "$seed" --epochs 15
  done
done

# F-14: reverse accent direction (3 seeds).
for seed in 0 1 2; do
  run "results/recompute/reverse/fourcell_melcnn_g711_alaw_reverse_s${seed}.json" \
    "stageb_reverse_s${seed}.log" \
    python3 -u scripts/recompute/reverse_direction.py --seed "$seed" --epochs 15
done

# F-9: joint codec + accent augmentation (3 seeds, 15 epochs for 13k fit).
for seed in 0 1 2; do
  run "results/recompute/codec_aug/fourcell_melcnn_g711_alaw_codec_aug_s${seed}.json" \
    "stageb_codec_aug_s${seed}.log" \
    python3 -u scripts/recompute/codec_aug.py --seed "$seed" --epochs 12
done

# F-5: five-fold speaker-disjoint CV.
for fold in 0 1 2 3 4; do
  run "results/recompute/cv/fourcell_melcnn_g711_alaw_cv${fold}_s0.json" \
    "stageb_cv_fold${fold}.log" \
    python3 -u scripts/recompute/cv_folds.py --fold "$fold" --seed 0 --epochs 10
done
echo "=== stage B done $(date +%H:%M:%S)"
