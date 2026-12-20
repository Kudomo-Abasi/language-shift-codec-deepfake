#!/bin/bash
# Review 2 (advisor, 2026-12-20, item 7): the full-scale MelCNN and LCNN
# checkpoints, three seeds each, scored on the retained MLAAD-tiny four-cell
# split under three codecs, so mu-law and Opus carry seed dispersion.
# Reduced scale: tiny fakes, 600 utterances per class per cell.
set -eu
cd "$(dirname "$0")/../.."
for m in melcnn lcnn; do
  for s in 0 1 2; do
    out=results/review2/scores/${m}_full_s${s}_codecs.json
    [ -s "$out" ] && { echo "skip $out"; continue; }
    python3 scripts/recompute/score_dump.py --model $m \
      --checkpoint results/pilot/$m/g711_alaw/train_${m}_s${s}/best.pt \
      --seed $s --codecs g711_alaw,g711_ulaw,opus_16k --out "$out"
  done
done
echo DONE
