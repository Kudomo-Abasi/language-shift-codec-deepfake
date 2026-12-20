#!/usr/bin/env bash
# Sequential score-dump driver for the surviving checkpoints.
# One job at a time (8 GB Mac); every step skips when its output exists.
set -u
cd "$(dirname "$0")/../.."
mkdir -p results/recompute/scores logs

run() {
  local out="results/recompute/scores/$1"; shift
  if [ -s "$out" ]; then echo "skip $out"; return; fi
  echo "=== $(date +%H:%M:%S) $out"
  python3 -u scripts/recompute/score_dump.py --out "$out" "$@" \
    >> "logs/recompute_$(basename "$out" .json).log" 2>&1 \
    && echo "ok $out" || echo "FAIL $out"
}

MEL=results/pilot_melcnn/train/best.pt
MATRIX=g711_alaw,g711_ulaw,opus_16k,mp3_16k,aac_16k,lp4k,vad

# 1. MelCNN codec/control matrix on the validated split (seed 2).
run melcnn_tiny_s2_matrix.json --model melcnn --checkpoint $MEL --seed 2 --codecs $MATRIX
# 2. Packet-loss robustness: 5% frame loss over G.711 A-law.
run melcnn_tiny_s2_loss05.json --model melcnn --checkpoint $MEL --seed 2 --codecs g711_alaw --loss 0.05
# 3. Eval-split variance (same checkpoint, three deterministic splits).
run melcnn_tiny_s1.json --model melcnn --checkpoint $MEL --seed 1 --codecs g711_alaw
# 4. Secondaries.
for s in 0 1 2; do
  run rawnet2_tiny_s$s.json --model rawnet2 --checkpoint results/pilot_secondaries/train_s$s/best.pt --seed $s --codecs g711_alaw
done
for s in 0 1 2; do
  run lcnn_tiny_s$s.json --model lcnn --checkpoint results/pilot/lcnn/g711_alaw/train_lcnn_s$s/best.pt --seed $s --codecs g711_alaw
done
run aasist_tiny_s1.json --model aasist --checkpoint results/pilot/train/best.pt --seed 1 --codecs g711_alaw
echo "=== all dumps done $(date +%H:%M:%S)"
