#!/usr/bin/env python3
"""Advisor review 2 (2026-12-20), item 13: an acoustic audit of the four cells.

For the evaluation utterances of the retained MLAAD-tiny split (seed 0, the
same files the reduced-scale checks score), measure on the clean waveform and
on its G.711 A-law twin:

  duration (s), silence share (25 ms frames more than 40 dB below the
  utterance's loudest frame), spectral centroid (Hz), 85 % roll-off (Hz),
  and the share of spectral energy above 4 kHz.

Grouped by language group (matched EN / shifted DE) x class (bona fide /
spoof).  The detector sees exactly these files: the clean side is the
normalised 16 kHz mono PCM16 copy and the codec side the transcoded copy from
the same cache the evaluator reads.

    python3 scripts/review2/acoustic_audit.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/recompute"))

from py import codecs  # noqa: E402
from score_dump import tiny_splits  # noqa: E402

PER_GROUP = 300
SR = 16000


def features(x: np.ndarray) -> dict:
    x = x.astype(np.float64)
    if x.size == 0:
        return {}
    frame, hop = 400, 160
    n = 1 + max(0, (len(x) - frame) // hop)
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    fr = x[idx] * np.hanning(frame)[None, :]
    energy = 10 * np.log10((fr ** 2).mean(axis=1) + 1e-12)
    silence = float((energy < energy.max() - 40).mean())
    spec = np.abs(np.fft.rfft(fr, n=512, axis=1)) ** 2
    freqs = np.fft.rfftfreq(512, 1 / SR)
    voiced = energy >= energy.max() - 40
    s = spec[voiced].sum(axis=0) if voiced.any() else spec.sum(axis=0)
    total = s.sum() + 1e-12
    centroid = float((freqs * s).sum() / total)
    cum = np.cumsum(s) / total
    rolloff = float(freqs[np.searchsorted(cum, 0.85)])
    above4k = float(s[freqs > 4000].sum() / total)
    return {"duration": len(x) / SR, "silence": silence, "centroid": centroid,
            "rolloff": rolloff, "above4k": above4k}


def main() -> None:
    fit, val, matched, shifted, records = tiny_splits(0)
    rng = np.random.default_rng(0)
    groups = {}
    for name, cell in (("matched", matched), ("shifted", shifted)):
        for label in (0, 1):
            pool = [r for r in cell if r.label == label]
            pick = rng.choice(len(pool), size=min(PER_GROUP, len(pool)),
                              replace=False)
            groups[(name, label)] = [pool[i] for i in sorted(pick)]

    out = {}
    for (name, label), recs in groups.items():
        rows = {"clean": [], "codec": []}
        for r in recs:
            clean = codecs.normalise_cached(Path(r.path))
            coded = codecs.channel_path(Path(r.path), "g711_alaw", seed=0)
            for key, path in (("clean", clean), ("codec", coded)):
                x, sr = codecs.read_wav(path)
                if sr != SR:
                    raise SystemExit(f"{path}: sample rate {sr}")
                rows[key].append(features(np.asarray(x)))
        summary = {}
        for key, lst in rows.items():
            summary[key] = {k: [float(np.mean([d[k] for d in lst])),
                                float(np.std([d[k] for d in lst], ddof=1))]
                            for k in lst[0]}
        tag = f"{name}_{'bona' if label == 0 else 'spoof'}"
        out[tag] = {"n": len(recs), **summary}
        print(tag, len(recs), {k: round(v[0], 3) for k, v in summary["clean"].items()},
              "->", {k: round(v[0], 3) for k, v in summary["codec"].items()},
              flush=True)
    dst = ROOT / "results/review2/acoustic_audit.json"
    dst.write_text(json.dumps(out, indent=1))
    print("wrote", dst)


if __name__ == "__main__":
    main()
