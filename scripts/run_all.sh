#!/usr/bin/env bash
# Full experiment: manifests -> training (both arms) -> four-cell evaluation.
#
#   V4_DATA_DIR=/data/v4 bash scripts/run_all.sh
#
# One heavy thing at a time: the training loop is the RAM/GPU user, so the
# seeds and models are run sequentially.
set -euo pipefail
cd "$(dirname "$0")/.."

DATA="${V4_DATA_DIR:-data}"
MODELS="${V4_MODELS:-aasist lcnn rawnet2}"
SEEDS="${V4_SEEDS:-0 1 2}"
CODECS="${V4_CODECS:-g711_alaw g711_ulaw opus_16k}"

echo "== manifests =="
python3 -m py.run manifest --dataset mailabs   --root "$DATA/M-AILABS" --out manifests/mailabs.csv
python3 -m py.run manifest --dataset mlaad     --root "$DATA/MLAAD"    --out manifests/mlaad.csv
python3 -m py.run manifest --dataset vctk      --root "$DATA/VCTK"     --out manifests/vctk.csv
python3 -m py.run manifest --dataset cremad    --root "$DATA/CREMA-D"  --out manifests/cremad.csv
python3 -m py.run manifest --dataset asvspoof5 --root "$DATA/ASVspoof5" --out manifests/asvspoof5.csv
python3 -m py.run manifest --dataset wavefake  --root "$DATA/WaveFake" --out manifests/wavefake.csv

python3 - <<'PY'
import csv, glob
rows = []
fields = None
for path in sorted(glob.glob("manifests/*.csv")):
    if path.endswith(("train.csv", "test_all.csv", "matched.csv", "shifted.csv")):
        continue
    with open(path) as fh:
        r = csv.DictReader(fh)
        fields = r.fieldnames
        rows.extend(r)
with open("manifests/all.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader(); w.writerows(rows)
print(len(rows), "records -> manifests/all.csv")
PY

echo "== split =="
python3 -m py.run split --manifest manifests/all.csv --out-dir manifests \
    --test-fraction 0.2 --accent-mode language --seed 0

for model in $MODELS; do
  for seed in $SEEDS; do
    echo "== train $model seed=$seed arm=clean =="
    python3 -m py.run train --train manifests/train.csv --val manifests/test_all.csv \
        --model "$model" --seed "$seed" --arm clean \
        --out "results/train/${model}_s${seed}_clean"

    for codec in $CODECS; do
      echo "== evaluate $model seed=$seed codec=$codec =="
      python3 -m py.run evaluate \
          --checkpoint "results/train/${model}_s${seed}_clean/best.pt" \
          --model "$model" --matched manifests/matched.csv \
          --shifted manifests/shifted.csv --codec "$codec" \
          --seed "$seed" \
          --out "results/eval/${model}_s${seed}_clean_${codec}.json"
    done
  done
done

echo "== aggregate =="
python3 -m py.aggregate
