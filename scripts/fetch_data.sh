#!/usr/bin/env bash
# Download the public corpora.  Run this on the remote GPU box, never on the
# 8 GB Mac: the full set is hundreds of GB and the Mac has ~12 GB free.
#
#   bash scripts/fetch_data.sh /data/v4
#
# Nothing here records audio.  Every file is downloaded from a public corpus.
set -euo pipefail

DEST="${1:-/data/v4}"
mkdir -p "$DEST"
cd "$DEST"

echo "== MLAAD (synthetic, 51 languages, gated) =="
if [ ! -d MLAAD ]; then
  huggingface-cli login          # accept the licence at hf.co/datasets/mueller91/MLAAD first
  huggingface-cli download mueller91/MLAAD --repo-type dataset --local-dir MLAAD
fi

echo "== ASVspoof 5 (synthetic, challenge attacks) =="
if [ ! -d ASVspoof5 ]; then
  mkdir -p ASVspoof5
  # Zenodo record 14498690; the exact file list is on the record page.
  wget -c "https://zenodo.org/records/14498690/files/ASVspoof5.part00.tar.gz" -P ASVspoof5
  echo "Download the remaining part files from the same Zenodo record, then:"
  echo "  cat ASVspoof5/ASVspoof5.part*.tar.gz | tar -xz -C ASVspoof5"
fi

echo "== VCTK (bona fide, 110 speakers with accent labels) =="
if [ ! -d VCTK ]; then
  mkdir -p VCTK
  wget -c "https://datashare.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip" -O VCTK/VCTK.zip
  unzip -q VCTK/VCTK.zip -d VCTK
fi

echo "== CREMA-D (bona fide, emotional speech) =="
if [ ! -d CREMA-D ]; then
  mkdir -p CREMA-D
  wget -c "https://github.com/CheyneyComputerScience/CREMA-D/archive/refs/heads/master.zip" -O CREMA-D/crema.zip
  unzip -q CREMA-D/crema.zip -d CREMA-D
fi

echo "== L2-ARCTIC (bona fide, six L1 backgrounds) =="
if [ ! -d L2-ARCTIC ]; then
  mkdir -p L2-ARCTIC
  echo "Request access at https://psi.engr.tamu.edu/l2-arctic-corpus/ then copy the tarball here."
fi

echo "== WaveFake (synthetic, vocoder-focused) =="
if [ ! -d WaveFake ]; then
  mkdir -p WaveFake
  wget -c "https://zenodo.org/records/5642694/files/generated_audio.zip" -O WaveFake/generated_audio.zip
  unzip -q WaveFake/generated_audio.zip -d WaveFake
fi

echo "== M-AILABS (bona fide, multilingual counterpart of MLAAD) =="
if [ ! -d M-AILABS ]; then
  mkdir -p M-AILABS
  echo "Download from https://www.caito.de/2019/01/03/the-m-ailabs-speech-dataset/ and unpack here."
fi

echo "Done. Expected layout:"
echo "  $DEST/MLAAD/<lang>/<file>.wav"
echo "  $DEST/M-AILABS/<lang>/<speaker>/<file>.wav"
echo "  $DEST/VCTK/wav48/pXXX/pXXX_YYY.wav + speaker-info.txt"
echo "  $DEST/CREMA-D/AudioWAV/<id>_<sentence>_<emotion>_<intensity>.wav"
echo "  $DEST/ASVspoof5/..."
echo "  $DEST/WaveFake/<generator>/<file>.wav"
