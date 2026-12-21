#!/bin/bash
# Review 2, item 7, at full scale: the full-scale MelCNN and LCNN checkpoints
# (three seeds each) scored on the full-scale paired test split, rebuilt from
# each run's manifest, under G.711 A-law, mu-law and Opus. A-law is included so
# the rebuild can be checked against the cells reported in Chapter IV.
#
# Needs the fakes from scripts/recompute/fetch_fullscale_eval.py. The codec
# cache is keyed by seed, so each seed gets its own cache directory, emptied
# once both models have used it (this Mac has about 14 GB free).
set -eu
cd "$(dirname "$0")/../.."
CACHE_ROOT="${CACHE_ROOT:-cache/fullscale_codecs}"
for s in 0 1 2; do
  export V4_CACHE_DIR="$CACHE_ROOT/s$s"
  for m in melcnn lcnn; do
    out=results/review2/scores/${m}_fullscale_s${s}_codecs.json
    [ -s "$out" ] && { echo "skip $out"; continue; }
    free=$(df -m /System/Volumes/Data | awk 'NR==2{print $4}')
    [ "$free" -lt 3000 ] && { echo "STOP: only $free MB free before $out"; exit 3; }
    nice -n 5 python3 -W ignore scripts/recompute/score_dump.py --model $m \
      --checkpoint results/pilot/$m/g711_alaw/train_${m}_s${s}/best.pt \
      --fullscale-manifest results/pilot/$m/g711_alaw/manifest.csv \
      --seed $s --codecs g711_alaw,g711_ulaw,opus_16k --out "$out"
  done
  rm -rf "$V4_CACHE_DIR"
  echo "seed $s done; swap $(sysctl -n vm.swapusage | awk '{print $6}'), free disk $(df -m /System/Volumes/Data | awk 'NR==2{print $4}') MB"
done
echo DONE
