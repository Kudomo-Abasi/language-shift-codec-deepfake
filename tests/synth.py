"""Synthetic audio and corpus helpers for the test suite.

The tests must run on a machine with no corpora and no GPU, so every fixture
is generated here.
"""
from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SR = 16_000


def make_wav(path: Path, seconds: float = 1.0, freq: float = 220.0,
             noise: float = 0.01, sr: int = SR) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * sr)) / sr
    sig = 0.4 * np.sin(2 * np.pi * freq * t)
    sig += noise * np.random.default_rng(int(freq)).standard_normal(len(t))
    pcm = np.clip(sig, -1, 1)
    pcm = (pcm * 32767).astype("<i2")
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sr)
        fh.writeframes(pcm.tobytes())
    return path


def make_toy_corpus(root: Path, n_speakers: int = 4, per_speaker: int = 4,
                    seconds: float = 1.0) -> Path:
    """A balanced bona-fide/spoof corpus laid out like M-AILABS + MLAAD."""
    root = Path(root)
    for i in range(n_speakers):
        for j in range(per_speaker):
            label_root = root / ("mailabs" if j % 2 == 0 else "mlaad")
            sub = ("en" if label_root.name == "mailabs" else "de")
            make_wav(label_root / sub / f"spk{i}" / f"u{i}_{j}.wav",
                     seconds=seconds, freq=180 + 20 * i + j)
    return root
