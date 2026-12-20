"""Cached log-mel features.

The STFT is the expensive part of a spectrogram model and it is identical for
every epoch, so it is computed once per file and cached on disk.  Doing it
inside the model instead cost more wall-clock than training on this machine
(torch.stft has no MPS kernel, so it ran on the CPU while the GPU idled).
"""
from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from . import config  # noqa: F401  (module-level so cached_mel can see it)

N_MELS = 64
HOP = 256
WIN = 512


@lru_cache(maxsize=1)
def _mel_filterbank(sample_rate: int = config.SAMPLE_RATE) -> torch.Tensor:
    """HTK-style triangular mel filterbank, shape (n_mels, n_fft//2 + 1)."""
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    n_fft = WIN
    n_bins = n_fft // 2 + 1
    mels = np.linspace(hz_to_mel(40.0), hz_to_mel(sample_rate / 2.0), N_MELS + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sample_rate).astype(int)

    fb = np.zeros((N_MELS, n_bins), dtype=np.float32)
    for i in range(N_MELS):
        left, centre, right = bins[i], bins[i + 1], bins[i + 2]
        centre = max(centre, left + 1)
        right = max(right, centre + 1)
        for k in range(left, min(centre, n_bins)):
            fb[i, k] = (k - left) / (centre - left)
        for k in range(centre, min(right, n_bins)):
            fb[i, k] = (right - k) / (right - centre)
    return torch.from_numpy(fb)


def log_mel(wave: np.ndarray) -> np.ndarray:
    """``(T,)`` waveform -> ``(N_MELS, T')`` log-mel, float32."""
    t = torch.from_numpy(np.asarray(wave, dtype=np.float32))
    spec = torch.stft(t, n_fft=WIN, hop_length=HOP, win_length=WIN,
                      window=torch.hann_window(WIN), center=True,
                      return_complex=True).abs()
    mel = _mel_filterbank() @ spec            # (n_mels, frames)
    return torch.log(mel + 1e-6).numpy().astype(np.float32)


def _key(path: Path) -> str:
    st = Path(path).stat()
    raw = f"{path}|{st.st_mtime_ns}|{st.st_size}|{N_MELS}|{HOP}|{WIN}"
    return hashlib.sha1(raw.encode()).hexdigest()


def _cache_hit(dst: Path) -> bool:
    """True only when ``dst`` is a whole, loadable feature array.

    An empty or truncated file is the signature of a writer that was killed,
    so it is not a hit: it is deleted here and recomputed by the caller.  Size
    alone would be enough for the zero-byte case that actually occurred; the
    header check also catches a file cut short mid-array.
    """
    try:
        if dst.stat().st_size < 128:
            raise ValueError("truncated feature cache")
        with open(dst, "rb") as fh:
            if fh.read(6) != b"\x93NUMPY":
                raise ValueError("not an npy file")
        return True
    except (OSError, ValueError):
        dst.unlink(missing_ok=True)
        return False


def cached_mel(path: Path, cache_dir: Optional[Path] = None) -> Path:
    """Compute-and-cache wrapper; returns the path of the ``.npy`` feature."""
    cache_dir = Path(cache_dir or config.CACHE_DIR / "mel")
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / f"{_key(path)}.npy"
    if _cache_hit(dst):
        return dst
    from . import codecs
    path = Path(path)
    # MLAAD-tiny is already 16 kHz PCM16.  Copying every file into the
    # normalisation cache only to read it back filled the disk (4.4 GB for
    # 18 934 files), so normalise only when the source is not canonical.
    try:
        samples, sr = codecs.read_wav(path)
        if sr != config.SAMPLE_RATE:
            raise ValueError("not canonical")
    except Exception:
        # ASVspoof 2019 ships FLAC, which the stdlib `wave` reader cannot
        # open; decoding it through the ffmpeg normalisation cache would
        # write a ~128 KB wav per file (about 15 GB for the full protocol).
        # soundfile decodes FLAC natively, so try it before the cache.
        try:
            import soundfile as sf
            samples, sr = sf.read(str(path), dtype="float32")
            if getattr(samples, "ndim", 1) > 1:
                samples = samples.mean(axis=1)
            if sr != config.SAMPLE_RATE:
                raise ValueError("not canonical")
        except Exception:
            samples, sr = codecs.read_wav(codecs.normalise_cached(path))
    # float16 halves the cache; the loader casts back to float32, and the
    # quantisation (about 1e-3 of a log unit) is far below the per-utterance
    # standardisation the model applies anyway.
    # Written to a per-process temporary and renamed into place: `np.save`
    # straight to `dst` leaves a truncated file if the process is killed
    # mid-write (which happened on 2026-10-22 when a run was restarted), and
    # `dst.exists()` then treats that wreckage as a finished feature forever.
    # The rename is atomic, so a reader sees either no file or a whole one,
    # whichever of the DataLoader workers finishes first.
    tmp = dst.with_name(f"{dst.stem}.tmp{os.getpid()}.npy")
    np.save(tmp, log_mel(samples).astype(np.float16))
    os.replace(tmp, dst)
    return dst
