#!/bin/bash
# GPU run for the instrument checks (V4-148 and V4-132).
#
# Runs on the rented box, not on the laptop: sets up the corpus, runs the
# unit tests that guard the data path, then trains AASIST, LCNN and RawNet2
# with the published recipe (100 epochs, RawBoost, early stopping on dev) and
# writes a per-attack report beside each checkpoint.
#
# The laptop copies results/ back afterwards and destroys the instance;
# nothing here ever touches the pre-registered thresholds.
set -u
cd "$(dirname "$0")/.."

mkdir -p logs results/instrument_gpu data/asvspoof2019

echo "=== setup $(date -u) ==="
pip install -q soundfile pandas tqdm pyyaml scipy 2>&1 | tail -3
command -v ffmpeg >/dev/null || { apt-get update -qq && apt-get install -y -qq ffmpeg unzip wget; }

if [ ! -d data/asvspoof2019/LA ]; then
  echo "downloading ASVspoof 2019 LA (7.12 GB)"
  wget -nv -O data/asvspoof2019/LA.zip \
    "https://datashare.ed.ac.uk/bitstreams/a9f87c35-f055-4015-80e2-2fdff0d46269/download"
  unzip -q data/asvspoof2019/LA.zip -d data/asvspoof2019
  rm -f data/asvspoof2019/LA.zip
fi

python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
PY

echo "=== unit tests $(date -u) ==="
python -m unittest tests.test_manifests tests.test_data_audio tests.test_models 2>&1 | tail -5

run_one () {
  model="$1"
  patience="$2"
  echo "=== $model (patience $patience) $(date -u) ==="
  python -u -m py.instrument \
    --data data/asvspoof2019/LA --device cuda --model "$model" \
    --augment --epochs 100 --patience "$patience" --dev-cap 10000 \
    --batch-size 32 --workers 8 --out results/instrument_gpu
  ckpt="results/instrument_gpu/train_${model}/best.pt"
  if [ -f "$ckpt" ]; then
    python -u scripts/instrument_report.py \
      --data data/asvspoof2019/LA --device cuda --model "$model" \
      --checkpoint "$ckpt" --out "results/instrument_gpu/report_${model}.json"
  else
    echo "MISSING checkpoint for $model -> $ckpt"
  fi
}

# The published recipe runs the full 100-epoch cosine schedule. The MPS run
# with patience 15 stopped at epoch 49, so its learning rate never decayed to
# zero -- that is not the published recipe. AASIST therefore runs all 100
# epochs here (patience > epochs); the secondaries keep ordinary early
# stopping because no published number gates them.
run_one aasist 100
run_one lcnn 15
run_one rawnet2 15

echo "=== DONE $(date -u) ==="
