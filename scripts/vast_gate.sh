#!/bin/bash
# The pre-registered secondary gate (§4 of docs/pre-registration.md) at full
# scale: does training on shifted-accent audio buy back EER on held-out
# shifted-accent speech?
#
# Three arms, identical held-out German books and identical seeds:
#   gate_plain  trains on English only, scored on the held-out 20% of German books
#   accent      trains on the same English data plus the other 80% of German
#               books, scored on that same held-out 20%
#   size_match  English only, topped up from the same fit books to the accent
#               arm's exact total size (V4-152). Without it "trained on the
#               shifted accent" and "trained on ~1,000 more utterances" cannot
#               be separated, because the plain arm is the smaller arm.
#
# The gate is the difference in cell C between the arms, against a fixed
# threshold of >= 3.0 EER points.  The main four-cell result (all German books
# held out) is a different experiment and is not re-run here.
#
#   bash scripts/vast_gate.sh            # download, verify, run the nine runs
#   MODELS="melcnn" SEEDS="0 1 2" bash scripts/vast_gate.sh
set -u
cd "$(dirname "$0")/.."

MODELS="${MODELS:-melcnn}"
SEEDS="${SEEDS:-0 1 2}"
ARMS="${ARMS:-gate_plain accent size_match}"
CODEC="${CODEC:-g711_alaw}"
EPOCHS="${EPOCHS:-40}"
PATIENCE="${PATIENCE:-8}"
LR="${LR:-1e-4}"
TRAIN_CAP="${TRAIN_CAP:-4000}"
EVAL_CAP="${EVAL_CAP:-1200}"
BATCH="${BATCH:-64}"
PY="${PY:-python3}"

mkdir -p logs results

# The corpus and the pairing proof are vast_fullscale.sh's job; running it with
# no models downloads and verifies, then exits without training.
# NOTE: MODELS must be a non-empty value that is not a model name.  An empty
# string is indistinguishable from "unset" inside vast_fullscale.sh, whose
# `${MODELS:-melcnn}` then trains the whole primary four-cell run before the
# gate ever starts (observed 2026-10-23: two melcnn seeds were re-run and
# their result files overwritten).  `none` matches no model and downloads only.
if [ ! -d data/mlaad_full/fake ] || [ ! -d data/mlaad_tiny/original ]; then
  echo "=== fetching the corpus via vast_fullscale.sh ==="
  MODELS=none bash scripts/vast_fullscale.sh || exit 1
fi

# `data/mlaad_full/fake` existing is NOT proof the download finished -- the
# directory appears with the first file, so an interrupted fetch would be taken
# as a complete corpus and silently train on whatever arrived. The counter the
# fetcher writes is the only honest check: it is equal only after every file
# was fetched (or already present).
count_done=$(cut -d/ -f1 logs/fetch_counter.txt 2>/dev/null || echo 0)
count_want=$(cut -d/ -f2 logs/fetch_counter.txt 2>/dev/null || echo 0)
if [ "${count_done:-0}" != "${count_want:-x}" ] || [ "${count_want:-0}" = "0" ]; then
  echo "=== corpus incomplete ($count_done/$count_want) -- resuming the fetch ==="
  "$PY" scripts/vast_fetch_fakes.py "${HF_WORKERS:-32}" || exit 1
fi

"$PY" - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
PY

for model in $MODELS; do
  for arm in $ARMS; do
    for seed in $SEEDS; do
      out="results/gate/${model}/${CODEC}"
      f="fourcell_${model}_${CODEC}_${arm}_s${seed}.json"
      if [ -f "$out/$f" ]; then
        echo "=== $arm $model seed $seed -- exists, skipping"
        continue
      fi
      echo "=== $arm $model seed $seed $(date -u) ==="
      mkdir -p "$out"
      "$PY" -u -m py.pilot --model "$model" --seed "$seed" --arm "$arm" \
        --corpus-tag gate \
        --epochs "$EPOCHS" --patience "$PATIENCE" --lr "$LR" \
        --train-cap "$TRAIN_CAP" --eval-cap "$EVAL_CAP" \
        --batch-size "$BATCH" --workers 6 --codec "$CODEC" --device cuda \
        --data data/mlaad_tiny --fake-data data/mlaad_full/fake \
        --out "$out" \
        || echo "!! $arm $model seed $seed failed; continuing" >&2
    done
  done
done

"$PY" -m py.aggregate || true
echo "=== GATE DONE $(date -u) ==="
