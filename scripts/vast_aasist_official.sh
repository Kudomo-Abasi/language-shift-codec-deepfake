#!/bin/bash
# Review 2 (2026-12-20): retrain AASIST on its own published network and recipe
# (clovaai/aasist, models/AASIST.py + config/AASIST.conf) and run the ASVspoof
# 2019 LA instrument check, to settle whether the earlier AASIST failure belongs
# to AASIST or to this pipeline. Public data only; no token needed.
#
#   EPOCHS=100 bash scripts/vast_aasist_official.sh     # on the rented box
set -u
cd "$(dirname "$0")/.."
EPOCHS="${EPOCHS:-100}"
mkdir -p logs results/instrument_official data/asvspoof2019

echo "=== setup $(date -u) ==="
pip install -q soundfile pandas tqdm pyyaml scipy 2>&1 | tail -3
command -v unzip >/dev/null || { apt-get update -qq && apt-get install -y -qq unzip wget; }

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

echo "=== aasist_official, official recipe, $EPOCHS epochs $(date -u) ==="
python -u -m py.instrument \
  --data data/asvspoof2019/LA --device cuda --model aasist_official \
  --recipe official --feature wave_raw --lr 1e-4 --batch-size 24 \
  --eval-batch-size 64 --epochs "$EPOCHS" --patience "$EPOCHS" \
  --workers 8 --out results/instrument_official
echo "=== AASIST OFFICIAL DONE $(date -u) ==="
