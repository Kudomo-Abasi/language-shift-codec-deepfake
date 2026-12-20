#!/bin/bash
# Four-cell pilot for the two secondary detectors, on the rented GPU (V4-132).
#
# The primary result uses MelCNN because AASIST failed its instrument check.
# This run asks the question the primary cannot answer alone: is the sign of
# the interaction a property of the data, or of one detector?  LCNN and
# RawNet2 are trained from scratch on the same MLAAD-tiny partitions, the same
# seed, the same codec, and evaluated through the same four cells.
#
# Nothing here changes the pre-registered thresholds: these are reported
# secondaries, and their instrument runs carry no verdict because no published
# ASVspoof 2019 LA reference is registered for either.
set -u
cd "$(dirname "$0")/.."

mkdir -p logs data results

echo "=== setup $(date -u) ==="
pip install -q soundfile pandas tqdm pyyaml scipy huggingface_hub 2>&1 | tail -2

if [ ! -d data/mlaad_tiny/original ]; then
  echo "downloading MLAAD-tiny"
  python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("mueller91/MLAAD-tiny", repo_type="dataset",
                  local_dir="data/mlaad_tiny_raw", max_workers=8)
PY
  # The HF repo nests the two class folders one level down in most snapshots;
  # normalise to the layout py.manifests.scan_mlaad_tiny expects.
  if [ -d data/mlaad_tiny_raw/original ]; then
    ln -sfn "$(pwd)/data/mlaad_tiny_raw" data/mlaad_tiny
  else
    found=$(find data/mlaad_tiny_raw -maxdepth 3 -type d -name original | head -1)
    mkdir -p data/mlaad_tiny
    ln -sfn "$(cd "$(dirname "$found")" && pwd)" data/mlaad_tiny
  fi
fi
find -L data/mlaad_tiny -maxdepth 2 -type d | head -5
n=$(find -L data/mlaad_tiny -name '*.wav' | wc -l)
echo "wav files: $n"

python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
PY

for model in lcnn rawnet2; do
  for seed in 0 1 2; do
    echo "=== $model seed $seed $(date -u) ==="
    python -u -m py.pilot --model "$model" --seed "$seed" --epochs 20 \
      --patience 8 --lr 1e-3 --train-cap 4000 --eval-cap 600 \
      --workers 4 --codec g711_alaw --device cuda
  done
done

python -m py.aggregate
echo "=== PILOT DONE $(date -u) ==="
