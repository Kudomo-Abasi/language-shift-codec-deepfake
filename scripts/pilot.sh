#!/usr/bin/env bash
# Real pilot on MLAAD-tiny, on the local Mac's GPU.
#
#   EPOCHS=20 SEEDS="0 1 2" bash scripts/pilot.sh
#
# Each seed trains one detector from scratch and evaluates the four cells.
# The aggregator then prints the paper's table.
set -euo pipefail
cd "$(dirname "$0")/.."

EPOCHS="${EPOCHS:-20}"
SEEDS="${SEEDS:-0 1 2}"
CODEC="${CODEC:-g711_alaw}"
MODEL="${MODEL:-melcnn}"
PATIENCE="${PATIENCE:-8}"
LR="${LR:-1e-3}"
TRAIN_CAP="${TRAIN_CAP:-4000}"
EVAL_CAP="${EVAL_CAP:-600}"
WORKERS="${WORKERS:-0}"        # 4 workers thrashed the 8 GB Mac into swap

for s in $SEEDS; do
  echo "=== seed $s (model=$MODEL epochs=$EPOCHS codec=$CODEC) ==="
  python3 -m py.pilot --model "$MODEL" --seed "$s" --epochs "$EPOCHS" \
    --patience "$PATIENCE" --lr "$LR" --train-cap "$TRAIN_CAP" \
    --eval-cap "$EVAL_CAP" --workers "$WORKERS" --codec "$CODEC"
done

python3 -m py.aggregate
