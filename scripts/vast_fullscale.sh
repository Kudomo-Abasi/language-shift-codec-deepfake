#!/bin/bash
# Full-scale four-cell run on the rented GPU (V4-113 .. V4-116).
#
# The corpus decision, recorded here rather than rediscovered on the box:
#
#   real class  = MLAAD-tiny `original/` (public, paired with the fakes)
#   fake class  = full MLAAD `fake/`, restricted to the generators that exist
#                 in *both* en and de, so the accent contrast cannot be
#                 explained by a change of generator family
#
# Full MLAAD contains ONLY fakes (top level is `fake/`), and its fakes carry
# the `<book>_<chapter>_f<segment>` name of the LibriVox original they were
# made from. MLAAD-tiny ships those same books as originals (60 of 61 sampled
# `fake/en/ChatTTS` books), so pairing the two keeps label and recording chain
# from being confounded -- which is exactly what pairing the fakes with VCTK
# would have broken: audiobook-derived fakes against studio recordings can be
# separated by the recording chain alone.
#
# Resumable: every result JSON that already exists is skipped, so a restarted
# instance (new host, new port) re-enters the loop and keeps what was done.
#
# Env (all optional):
#   HF_TOKEN        gated-repo token. Read from ~/.cache/huggingface/token if
#                   unset -- the launcher writes it there over ssh stdin.
#   LANGS           languages to download                (default: "en de")
#   GENS            generators, or "auto" for the en&&de intersection
#                                                        (default: auto)
#   MAX_GENS        cap on the auto generator list       (default: 12)
#   MODELS          detectors to run      (default: "melcnn lcnn rawnet2 aasist")
#   SEEDS           seeds for every model except aasist  (default: "0 1 2")
#   AASIST_SEEDS    seeds for aasist                     (default: "0")
#   CODEC           channel cell's codec                 (default: g711_alaw)
#   TRAIN_CAP       utterances per class for fitting     (default: 40000)
#   EVAL_CAP        evaluation utterances per class      (default: 4000)
#   EPOCHS PATIENCE LR BATCH
set -u
cd "$(dirname "$0")/.."

HF_TOKEN="${HF_TOKEN:-$(cat ~/.cache/huggingface/token 2>/dev/null || true)}"
if [ -z "${HF_TOKEN}" ]; then
  echo "no HF token: export HF_TOKEN or write ~/.cache/huggingface/token" >&2
  exit 2
fi
export HF_TOKEN

LANGS="${LANGS:-en de}"
GENS="${GENS:-auto}"
MAX_GENS="${MAX_GENS:-12}"
HF_WORKERS="${HF_WORKERS:-8}"
MODELS="${MODELS:-melcnn lcnn rawnet2 aasist}"
SEEDS="${SEEDS:-0 1 2}"
AASIST_SEEDS="${AASIST_SEEDS:-0}"
CODEC="${CODEC:-g711_alaw}"
# The caps are per class, and the *real* class is the binding one: MLAAD-tiny
# ships 6,070 en and 1,320 de originals, so ~4,000/class for fitting and
# ~1,200/class for evaluation is what the paired design can actually support.
# Raising them only admits more fakes, which turns the classes lopsided
# (the fake pool is ~34,000 per language) without adding a single real speaker.
TRAIN_CAP="${TRAIN_CAP:-4000}"
EVAL_CAP="${EVAL_CAP:-1200}"
EPOCHS="${EPOCHS:-40}"
PATIENCE="${PATIENCE:-8}"
LR="${LR:-1e-4}"
BATCH="${BATCH:-64}"

export LANGS GENS MAX_GENS HF_WORKERS

mkdir -p logs data results
# The Vast base image ships python3 only; plain `python` does not exist.
PY="${PY:-python3}"

echo "=== setup $(date -u) ==="
# The Vast base image ships CUDA but not torch; the official pytorch images
# failed to start on several hosts with a CDI device-injection error, so the
# base image is the one that boots and torch is installed here instead.
"$PY" -c "import torch" 2>/dev/null || \
  pip install -q torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121 2>&1 | tail -2
pip install -q soundfile pandas tqdm pyyaml scipy huggingface_hub 2>&1 | tail -2

# ---------------------------------------------------------------- download --
# The Hub rate-limits the resolve endpoint from datacenter IPs: the pilot's
# first attempt died on a 429 after ~40 files. max_workers=2 plus an outer
# retry loop is what completed 15,290 files last time, so it is repeated here
# rather than rediscovered.

# 1. MLAAD-tiny: public, ~3.5 GB, and the only source of *paired* real speech.
if [ ! -d data/mlaad_tiny/original ]; then
  echo "downloading MLAAD-tiny (real class, paired)"
  "$PY" - <<'PY'
import os, sys, time
from huggingface_hub import snapshot_download
last = None
for attempt in range(1, 9):
    try:
        snapshot_download("mueller91/MLAAD-tiny", repo_type="dataset",
                          local_dir="data/mlaad_tiny",
                          # Only the originals: the tiny repo's own fake/ side
                          # is 11,500 files the full-scale run does not use.
                          allow_patterns=["original/**"],
                          max_workers=int(os.environ["HF_WORKERS"]))
        break
    except Exception as e:
        last = e
        wait = min(600, 30 * 2 ** (attempt - 1))
        print(f"attempt {attempt} failed: {type(e).__name__}: {e}; sleeping {wait}s",
              flush=True)
        time.sleep(wait)
else:
    sys.exit(f"MLAAD-tiny download failed after 8 attempts: {last}")
PY
fi
n=$(find data/mlaad_tiny/original -name '*.wav' 2>/dev/null | wc -l)
echo "real-class wav files: $n"
if [ "$n" -lt 1000 ]; then
  echo "fewer than 1000 originals -- refusing to continue" >&2
  exit 3
fi

# 2. Full MLAAD fakes, restricted to generators present in every language, so
#    the matched (en) and shifted (de) cells differ in language only.
if [ ! -d data/mlaad_full/fake ]; then
  echo "downloading full MLAAD subset: langs={$LANGS} gens={$GENS}"
  "$PY" - <<'PY'
import os, sys, time
from huggingface_hub import HfApi, hf_hub_download

api = HfApi(token=os.environ["HF_TOKEN"])
langs = os.environ["LANGS"].split()
gens = os.environ["GENS"]
max_gens = int(os.environ["MAX_GENS"])

available = {}
for lang in langs:
    files = api.list_repo_tree("mueller91/MLAAD", path_in_repo=f"fake/{lang}",
                               repo_type="dataset", recursive=False)
    # `fake/<lang>/<generator>` is two slashes deep; deeper entries are files.
    available[lang] = {f.path.split("/")[-1] for f in files
                       if getattr(f, "path", "").count("/") == 2}

if gens == "auto":
    shared = sorted(set.intersection(*available.values()))
    if not shared:
        sys.exit(f"no generator is present in every language {langs}")
    chosen = shared[:max_gens]
    print(f"generators present in all of {langs}: {len(shared)}; "
          f"taking {len(chosen)}", flush=True)
else:
    chosen = gens.split()
    missing = {l: sorted(set(chosen) - available.get(l, set())) for l in langs}
    missing = {l: m for l, m in missing.items() if m}
    if missing:
        sys.exit(f"generators not available for some language: {missing}")

print("generators:", ", ".join(chosen), flush=True)
with open("logs/generators.txt", "w") as fh:
    fh.write("\n".join(chosen) + "\n")

# List only the 12 x 2 directories we want, then fetch their files directly.
# `snapshot_download(allow_patterns=...)` enumerates the WHOLE repo first --
# ~1 M files / 183 GB -- and sat for 11 minutes without fetching a byte, so it
# is not used here.
from concurrent.futures import ThreadPoolExecutor

wanted = []
for lang in langs:
    for g in chosen:
        try:
            for f in api.list_repo_tree("mueller91/MLAAD",
                                        path_in_repo=f"fake/{lang}/{g}",
                                        repo_type="dataset", recursive=True):
                if getattr(f, "size", None) is not None:
                    wanted.append(f.path)
        except Exception as e:
            print(f"listing {lang}/{g} failed: {e}", flush=True)
print(f"files to fetch: {len(wanted)}", flush=True)


def fetch(path, tries=6):
    for attempt in range(tries):
        try:
            hf_hub_download("mueller91/MLAAD", path, repo_type="dataset",
                            local_dir="data/mlaad_full")
            return True
        except Exception as e:
            if attempt == tries - 1:
                print(f"FAILED {path}: {e}", flush=True)
                return False
            time.sleep(min(120, 5 * 2 ** attempt))


done = failed = 0
with ThreadPoolExecutor(max_workers=int(os.environ["HF_WORKERS"])) as ex:
    for ok in ex.map(fetch, wanted):
        done += 1
        failed += (not ok)
        if done % 500 == 0:
            print(f"  fetched {done}/{len(wanted)} ({failed} failed)", flush=True)
print(f"download complete: {done - failed} ok, {failed} failed", flush=True)
# Proof of completeness for anything that re-enters this box later: the
# directory exists from the first file onwards, so its presence is not proof.
with open("logs/fetch_counter.txt", "w") as fh:
    if not failed:
        fh.write(f"{done}/{len(wanted)}\n")
    else:
        fh.write(f"{done - failed}/{len(wanted)}\n")
if failed:
    sys.exit(f"{failed} files failed to download")
PY
fi

n=$(find data/mlaad_full -name '*.wav' | wc -l)
echo "wav files downloaded: $n"
if [ "$n" -lt 1000 ]; then
  echo "fewer than 1000 wav files -- refusing to train on that" >&2
  exit 3
fi

# 3. The pairing is the design. Prove it on the downloaded data: if no fake
#    shares a book with an original, the two classes are separable by book
#    identity alone and every number below would be meaningless.
"$PY" - <<'PY'
import re, sys, collections
from pathlib import Path

def book(name):
    s = re.sub(r"_f\d+$", "", name)
    return re.sub(r"_\d+$", "", s)

def books(root):
    return {book(p.stem) for p in Path(root).rglob("*.wav")}

ok = True
for lang in Path("data/mlaad_tiny/original").iterdir():
    if not lang.is_dir():
        continue
    real = books(lang)
    fake = books(Path("data/mlaad_full/fake") / lang.name)
    if not fake:
        print(f"  {lang.name}: no fakes downloaded")
        continue
    shared = real & fake
    print(f"  {lang.name}: {len(real)} real books, {len(fake)} fake books, "
          f"{len(shared)} paired")
    if not shared:
        ok = False
if not ok:
    sys.exit("no real/fake book overlap -- label would be confounded with book")
PY

n=$(find data/mlaad_full -name '*.wav' | wc -l)

"$PY" - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
PY

# ------------------------------------------------------------------- train --
for model in $MODELS; do
  if [ "$model" = "aasist" ]; then seeds="$AASIST_SEEDS"; else seeds="$SEEDS"; fi
  for seed in $seeds; do
    out="results/pilot/${model}/${CODEC}/s${seed}.json"
    if [ -f "$out" ]; then
      echo "=== $model seed $seed -- exists, skipping ($out)"
      continue
    fi
    echo "=== $model seed $seed $(date -u) ==="
    mkdir -p "$(dirname "$out")"
    "$PY" -u -m py.pilot --model "$model" --seed "$seed" \
      --epochs "$EPOCHS" --patience "$PATIENCE" --lr "$LR" \
      --train-cap "$TRAIN_CAP" --eval-cap "$EVAL_CAP" \
      --batch-size "$BATCH" --workers 6 --codec "$CODEC" --device cuda \
      --data data/mlaad_tiny --fake-data data/mlaad_full/fake \
      --out "$(dirname "$out")" \
      || echo "!! $model seed $seed failed; continuing" >&2
  done
done

"$PY" -m py.aggregate || true
echo "=== FULLSCALE DONE $(date -u) ==="
