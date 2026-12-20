"""Central configuration for thesis-v4.

Everything a run depends on lives here so that a results file can be read
alongside the one file that produced it.  Paths are resolved relative to the
repository root; no absolute path is baked in.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(os.environ.get("V4_DATA_DIR", ROOT / "data"))
MANIFEST_DIR = ROOT / "manifests"
RESULTS_DIR = ROOT / "results"
CACHE_DIR = Path(os.environ.get("V4_CACHE_DIR", ROOT / "cache"))

SAMPLE_RATE = 16_000
CROP_SECONDS = 4.0
CROP_SAMPLES = int(SAMPLE_RATE * CROP_SECONDS)  # 64_000

# Detector training defaults.  Seeds are fixed so that the four cells share
# exactly the same initialisation and data order.
DEFAULT_SEEDS = (0, 1, 2)
BATCH_SIZE = 32
EPOCHS = 30
LR = 1e-4
WEIGHT_DECAY = 1e-4
EARLY_STOP_PATIENCE = 5

# ---------------------------------------------------------------------------
# Codec matrix.  Names are stable identifiers used as cache keys and in the
# results JSON; the ffmpeg arguments implement the condition.
# ---------------------------------------------------------------------------
CODECS: Dict[str, List[str]] = {
    # Narrowband telephony, A-law, 8 kHz.
    "g711_alaw": ["-ar", "8000", "-ac", "1", "-c:a", "pcm_alaw", "-f", "wav"],
    # Narrowband telephony, mu-law, 8 kHz.
    "g711_ulaw": ["-ar", "8000", "-ac", "1", "-c:a", "pcm_mulaw", "-f", "wav"],
    # Wideband VoIP.
    "opus_16k": ["-ar", "16000", "-ac", "1", "-c:a", "libopus", "-b:a", "24k", "-f", "ogg"],
    # Mobile speech codec.
    "amr_nb": ["-ar", "8000", "-ac", "1", "-c:a", "libopencore_amrnb", "-b:a", "12.2k", "-f", "amr"],
    # GSM full-rate.
    "gsm": ["-ar", "8000", "-ac", "1", "-c:a", "libgsm", "-b:a", "13k", "-f", "gsm"],
    # Codec-matrix additions for the reviewer sweep (F-6).  libopencore_amrnb
    # and libgsm are not in the local ffmpeg build; MP3 and AAC are the
    # general-purpose lossy conditions that are.
    "mp3_16k": ["-ar", "16000", "-ac", "1", "-c:a", "libmp3lame", "-b:a", "32k", "-f", "mp3"],
    "aac_16k": ["-ar", "16000", "-ac", "1", "-c:a", "aac", "-b:a", "32k", "-f", "adts"],
    # Band-limit control (F-13): not a codec, but the same encode/decode
    # path with a 4 kHz low-pass, so it shares the channel cache machinery.
    "lp4k": ["-ar", "16000", "-ac", "1", "-af", "lowpass=f=4000",
             "-c:a", "pcm_s16le", "-f", "wav"],
    # VAD-trim control (F-16): drop silence before the detector sees the file.
    "vad": ["-ar", "16000", "-ac", "1",
            "-af", "silenceremove=start_periods=1:start_threshold=-45dB:"
                   "start_silence=0.1:stop_periods=-1:stop_threshold=-45dB:"
                   "stop_silence=0.1",
            "-c:a", "pcm_s16le", "-f", "wav"],
}

# Packet loss is applied after the codec by dropping fixed-length chunks and
# replacing them with zeros; the fraction is part of the condition name.
PACKET_LOSS_FRACTION = 0.05
PACKET_FRAME_MS = 20

# ---------------------------------------------------------------------------
# Four-cell design
# ---------------------------------------------------------------------------
CELLS = ("A", "B", "C", "D")
CELL_DESCRIPTION = {
    "A": "matched accent, clean channel",
    "B": "matched accent, codec channel",
    "C": "shifted accent, clean channel",
    "D": "shifted accent, codec channel",
}

# Pre-registered gate thresholds (fixed 2026-10-18, before any run).
GATE_GO_EER_POINTS = 5.0      # absolute interaction in EER percentage points
GATE_NOGO_EER_POINTS = 2.0    # below this the interaction is treated as null
GATE_SECONDARY_EER_POINTS = 3.0  # accent-aware gain that must reproduce

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_ALPHA = 0.05


@dataclass
class RunConfig:
    """Serialised with every training/evaluation run."""
    model: str = "aasist"
    seed: int = 0
    arm: str = "clean"          # clean | accent_aware
    train_dataset: str = "mix"
    eval_cells: tuple = CELLS
    codec: str = "g711_alaw"
    sample_rate: int = SAMPLE_RATE
    crop_samples: int = CROP_SAMPLES
    batch_size: int = BATCH_SIZE
    epochs: int = EPOCHS
    lr: float = LR
    weight_decay: float = WEIGHT_DECAY
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["eval_cells"] = list(d["eval_cells"])
        return d
