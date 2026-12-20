"""Channel simulation.

The channel axis of the four-cell design is a real transcoding, not a
perturbation of features: every file is encoded with the codec, decoded back,
and only then handed to the detector.  Packet loss is applied in the sample
domain after decoding, because that is where a losses show up in a real call.

The cache is content-addressed so a rerun of the same (file, codec, seed)
never re-encodes: reproducing a cell is free once it exists.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import config

_ENCODER_CACHE: Optional[Dict[str, bool]] = None


def _run(cmd: Sequence[str]) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"{proc.stderr.decode(errors='ignore')[-2000:]}"
        )


def available_encoders() -> Dict[str, bool]:
    """Which codecs in config.CODECS this ffmpeg build can actually produce."""
    global _ENCODER_CACHE
    if _ENCODER_CACHE is not None:
        return _ENCODER_CACHE
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    ).stdout.decode(errors="ignore")
    names = {
        "g711_alaw": "pcm_alaw",
        "g711_ulaw": "pcm_mulaw",
        "opus_16k": "libopus",
        "amr_nb": "libopencore_amrnb",
        "gsm": "libgsm",
        "mp3_16k": "libmp3lame",
        "aac_16k": "aac",
        "lp4k": "pcm_s16le",
        "vad": "pcm_s16le",
    }
    _ENCODER_CACHE = {k: (n in out) for k, n in names.items()}
    return _ENCODER_CACHE


def _wav_is_complete(path: Path) -> bool:
    """True when the file holds every frame its header promises.

    Costs one header read, not a full decode, so it is safe to run on a cache
    of tens of thousands of files.  ``getnframes`` alone is not enough: a wav
    truncated after the header still reports the original frame count, which
    is exactly how a half-written cache entry survived until training died.
    """
    try:
        with wave.open(str(path), "rb") as fh:
            frames = fh.getnframes()
            block = fh.getsampwidth() * fh.getnchannels()
    except Exception:
        return False
    return path.stat().st_size >= 44 + frames * block


def _normalise(src: Path, dst: Path) -> None:
    """Decode anything to mono 16 kHz PCM16 wav, atomically.

    The write goes to a sibling temporary file and is renamed into place, so
    an interrupted run (SIGKILL, OOM, a killed training job) can never leave a
    truncated wav under the final name.  A partial ``dst`` would otherwise be
    accepted by :func:`normalise_cached` on every later run and fail only when
    the wave reader reaches the missing tail.
    """
    # The temporary name carries the pid: two DataLoader workers can normalise
    # the same source at the same time, and a shared ".part" name makes one of
    # them rename the other's file out from under it (FileNotFoundError at the
    # replace).  A per-process temp keeps both writes independent; the rename
    # is atomic and the contents are identical, so the last one wins safely.
    tmp = dst.with_name(f"{dst.name}.{os.getpid()}.part")
    _run([
        "ffmpeg", "-nostdin", "-y", "-i", str(src),
        "-ar", str(config.SAMPLE_RATE), "-ac", "1",
        "-c:a", "pcm_s16le", "-f", "wav", str(tmp),
    ])
    os.replace(tmp, dst)


def _cache_key(src: Path, codec: str, loss_fraction: float, seed: int) -> str:
    st = src.stat()
    payload = json.dumps({
        "path": str(src.resolve()), "mtime": int(st.st_mtime), "size": st.st_size,
        "codec": codec, "loss": loss_fraction, "seed": seed,
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def read_wav(path: Path) -> tuple:
    with wave.open(str(path), "rb") as fh:
        sr = fh.getframerate()
        n = fh.getnframes()
        raw = fh.readframes(n)
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0, sr


def write_wav(path: Path, samples: np.ndarray, sr: int) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sr)
        fh.writeframes(pcm.tobytes())


def apply_packet_loss(samples: np.ndarray, sr: int, fraction: float,
                      frame_ms: int, seed: int) -> np.ndarray:
    """Zero out whole frames at random, as a dropped RTP packet would."""
    if fraction <= 0:
        return samples
    rng = np.random.default_rng(seed)
    frame = max(1, int(sr * frame_ms / 1000))
    out = samples.copy()
    n_frames = len(samples) // frame
    for i in range(n_frames):
        if rng.random() < fraction:
            out[i * frame:(i + 1) * frame] = 0.0
    return out


def transcode(src: Path, codec: str, cache_dir: Optional[Path] = None,
              loss_fraction: float = 0.0, frame_ms: int = config.PACKET_FRAME_MS,
              seed: int = 0) -> Path:
    """Return the path of the channel-simulated twin of *src*.

    The returned file is always mono 16 kHz PCM16 wav, so the detector never
    has to know which pipeline produced it.
    """
    src = Path(src)
    if codec not in config.CODECS:
        raise ValueError(f"unknown codec {codec!r}; known: {sorted(config.CODECS)}")
    cache_dir = Path(cache_dir or config.CACHE_DIR / "codec")
    key = _cache_key(src, codec, loss_fraction, seed)
    dst = cache_dir / f"{key}.wav"
    if dst.exists():
        return dst
    cache_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        norm = td / "norm.wav"
        _normalise(src, norm)

        suffix = {"opus_16k": ".ogg", "amr_nb": ".amr", "gsm": ".gsm",
                  "mp3_16k": ".mp3", "aac_16k": ".aac"}.get(codec, ".wav")
        encoded = td / f"encoded{suffix}"
        _run(["ffmpeg", "-nostdin", "-y", "-i", str(norm)]
             + config.CODECS[codec] + [str(encoded)])

        decoded = td / "decoded.wav"
        _run([
            "ffmpeg", "-nostdin", "-y", "-i", str(encoded),
            "-ar", str(config.SAMPLE_RATE), "-ac", "1",
            "-c:a", "pcm_s16le", "-f", "wav", str(decoded),
        ])

        samples, sr = read_wav(decoded)
        samples = apply_packet_loss(samples, sr, loss_fraction, frame_ms, seed)
        write_wav(dst, samples, sr)
    return dst


def transcode_many(items: Sequence[tuple], codec: str, **kwargs) -> List[Path]:
    """items: [(src, seed), ...].  Skips files already in the cache."""
    done: List[Path] = []
    for src, seed in items:
        done.append(transcode(Path(src), codec, seed=seed, **kwargs))
    return done


def channel_path(clean_path: Path, codec: str, seed: int = 0,
                 loss_fraction: float = 0.0) -> Path:
    """Convenience wrapper used by the evaluator."""
    return transcode(clean_path, codec, seed=seed, loss_fraction=loss_fraction)


def normalise_cached(src: Path, cache_dir: Optional[Path] = None) -> Path:
    """Decode to mono 16 kHz PCM16 wav, cached by content key.

    Clean-corpus files are often 48 kHz or stereo; the detector is only ever
    shown the normalised form so that the clean and codec cells differ in the
    channel alone.
    """
    src = Path(src)
    cache_dir = Path(cache_dir or config.CACHE_DIR / "clean")
    key = _cache_key(src, "clean", 0.0, 0)
    dst = cache_dir / f"{key}.wav"
    if dst.exists():
        if _wav_is_complete(dst):
            return dst
        # Written by a version of this module that was not atomic, or by a
        # run interrupted before the rename existed.  Rebuild it.
        dst.unlink(missing_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    _normalise(src, dst)
    return dst
