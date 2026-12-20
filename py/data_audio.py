"""Waveform loading, cropping and batching.

Two rules that the paper depends on:

1. Every waveform the model sees is mono 16 kHz, whether it came from the
   clean corpus or through a codec.  The clean path is normalised exactly the
   same way, so a difference between cells cannot be a sampling-rate artefact.
2. Training crops randomly and pads short files by tiling; evaluation always
   crops from the same deterministic offset, so repeated evaluation of the
   same file is identical.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from . import config, codecs
from .manifests import Record


def load_wave(path: Path) -> np.ndarray:
    # Canonical files are read in place; the normalisation cache is only for
    # sources the stdlib wav reader cannot open (ASVspoof 2019 is FLAC, and
    # routing every file through the cache writes ~128 KB per utterance).
    path = Path(path)
    try:
        import wave as _wave
        with _wave.open(str(path), "rb") as fh:
            channels, sr = fh.getnchannels(), fh.getframerate()
        if channels == 1 and sr == config.SAMPLE_RATE:
            return codecs.read_wav(path)[0]
    except Exception:
        pass
    try:
        import soundfile as sf
        samples, sr = sf.read(str(path), dtype="float32")
        if getattr(samples, "ndim", 1) > 1:
            samples = samples.mean(axis=1)
        if sr != config.SAMPLE_RATE:
            raise ValueError("not canonical")
        return samples.astype(np.float32)
    except Exception:
        pass
    normalised = codecs.normalise_cached(path)
    samples, sr = codecs.read_wav(normalised)
    if sr != config.SAMPLE_RATE:
        raise ValueError(f"{path}: expected {config.SAMPLE_RATE} Hz, got {sr}")
    return samples


def crop_or_pad(samples: np.ndarray, n: int, rng: Optional[np.random.Generator] = None,
                random_crop: bool = False) -> np.ndarray:
    if len(samples) == 0:
        return np.zeros(n, dtype=np.float32)
    if len(samples) < n:
        reps = int(np.ceil(n / len(samples)))
        samples = np.tile(samples, reps)
    if random_crop and rng is not None:
        start = int(rng.integers(0, len(samples) - n + 1))
    else:
        start = max(0, (len(samples) - n) // 2)
    return samples[start:start + n].astype(np.float32)


def peak_normalise(samples: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
    return samples / max(peak, eps)


def _default_path(rec: Record) -> Path:
    """Module-level so DataLoader workers can pickle it."""
    return Path(rec.path)


MEL_FRAMES = config.CROP_SAMPLES // 256
RAW_CROP_SAMPLES = 64_600  # nb_samp in clovaai/aasist config/AASIST.conf


def crop_or_pad_frames(feat: np.ndarray, n: int,
                       rng: Optional[np.random.Generator] = None,
                       random_crop: bool = False) -> np.ndarray:
    """Same contract as ``crop_or_pad`` but along the time axis of a feature."""
    if feat.shape[1] == 0:
        return np.zeros((feat.shape[0], n), dtype=np.float32)
    if feat.shape[1] < n:
        reps = int(np.ceil(n / feat.shape[1]))
        feat = np.tile(feat, (1, reps))
    if random_crop and rng is not None:
        start = int(rng.integers(0, feat.shape[1] - n + 1))
    else:
        start = max(0, (feat.shape[1] - n) // 2)
    return feat[:, start:start + n].astype(np.float32)


def rawboost(samples: np.ndarray, rng: np.random.Generator,
             prob: float = 0.5) -> np.ndarray:
    """A light RawBoost: convolutive, impulsive and additive noise.

    Tak et al. (2021) introduce these three perturbations, and they are what
    lets a detector generalise to spoofing attacks it never trained on: on
    ASVspoof 2019 LA the eval partition holds seven attack families absent
    from train and dev, so a model trained cleanly learns the training
    artifacts and misses the rest.  The published AASIST numbers are reported
    with this augmentation.  Each component is applied independently at
    ``prob``, which is milder than the full chain in the paper.
    """
    x = np.asarray(samples, dtype=np.float32)
    if len(x) == 0:
        return x

    if rng.random() < prob:  # convolutive: a small random room
        n = int(rng.integers(3, 16))
        h = rng.normal(0.0, 0.1, n).astype(np.float32)
        h[n // 2] += 1.0
        x = np.convolve(x, h, mode="same").astype(np.float32)

    if rng.random() < prob:  # impulsive: drop short bursts, as a lossy channel does
        for _ in range(int(rng.integers(1, 8))):
            start = int(rng.integers(0, len(x)))
            width = int(rng.integers(10, 200))
            x[start:start + width] = 0.0

    if rng.random() < prob:  # additive noise, 10-25 dB SNR
        snr_db = float(rng.uniform(10.0, 25.0))
        noise = rng.normal(0.0, 1.0, len(x)).astype(np.float32)
        p_sig = float(np.mean(x ** 2)) + 1e-12
        p_noi = float(np.mean(noise ** 2)) + 1e-12
        x = x + noise * np.sqrt(p_sig / (p_noi * 10 ** (snr_db / 10.0)))

    return x.astype(np.float32)


class AudioDataset(Dataset):
    """A manifest subset with a path resolver.

    path_fn lets the four-cell evaluator point the same record at its clean
    file or at its codec twin without rebuilding the dataset.
    """

    def __init__(self, records: Sequence[Record],
                 path_fn: Optional[Callable[[Record], Path]] = None,
                 train: bool = False, seed: int = 0,
                 feature: str = "wave",
                 augment: bool = False,
                 crop_samples: int = config.CROP_SAMPLES):
        self.records = list(records)
        self.path_fn = path_fn or _default_path
        self.train = train
        self.seed = seed
        self.feature = feature
        self.augment = augment
        self.crop_samples = crop_samples
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        path = self.path_fn(rec)
        if self.feature == "mel":
            from . import features
            feat = np.load(features.cached_mel(path)).astype(np.float32)
            feat = crop_or_pad_frames(feat, MEL_FRAMES, self._rng,
                                      random_crop=self.train)
            feat = (feat - feat.mean()) / (feat.std() + 1e-5)
            return torch.from_numpy(feat), torch.tensor(float(rec.label)), rec.utt_id
        wave = load_wave(path)
        if self.feature == "wave_raw":
            # The published AASIST recipe (clovaai/aasist): 64,600 samples fed
            # as decoded, with no peak scaling and no augmentation.
            wave = crop_or_pad(wave, RAW_CROP_SAMPLES, self._rng, random_crop=self.train)
            return torch.from_numpy(wave.astype(np.float32)), torch.tensor(float(rec.label)), rec.utt_id
        wave = crop_or_pad(wave, self.crop_samples, self._rng, random_crop=self.train)
        if self.augment:
            wave = rawboost(wave, self._rng)
        wave = peak_normalise(wave)
        return torch.from_numpy(wave), torch.tensor(float(rec.label)), rec.utt_id


def make_loader(records: Sequence[Record], batch_size: int = config.BATCH_SIZE,
                train: bool = False, seed: int = 0, num_workers: int = 0,
                path_fn: Optional[Callable[[Record], Path]] = None,
                balanced: bool = True, feature: str = "wave",
                augment: bool = False,
                crop_samples: int = config.CROP_SAMPLES) -> DataLoader:
    ds = AudioDataset(records, path_fn=path_fn, train=train, seed=seed,
                      feature=feature, augment=augment,
                      crop_samples=crop_samples)
    sampler = None
    if train and balanced:
        labels = np.array([r.label for r in records])
        counts = np.bincount(labels, minlength=2).astype(float)
        weights = 1.0 / np.maximum(counts[labels], 1.0)
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(weights, dtype=torch.double),
            num_samples=len(records), replacement=True,
            generator=torch.Generator().manual_seed(seed),
        )
    return DataLoader(
        ds, batch_size=batch_size, shuffle=(train and sampler is None),
        sampler=sampler, num_workers=num_workers, drop_last=False,
    )
