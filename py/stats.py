"""Speaker-level cluster bootstrap for the interaction term.

Why cluster and not utterance bootstrap: utterances from one speaker share a
voice, a microphone and a room.  Resampling utterances treats those as
independent observations and produces confidence intervals that are far too
narrow.  Resampling *speakers* is the conservative choice and the one the
pre-registered gate is written against.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import config
from .metrics import eer


Item = Dict[str, object]  # speaker, utt_id, label, clean, codec


def _evaluate(items: Sequence[Item], key: str) -> float:
    scores = [float(it[key]) for it in items]
    labels = [int(it["label"]) for it in items]
    return eer(scores, labels)


def _sample_speakers(items: Sequence[Item], speakers: Sequence[str],
                     rng: np.random.Generator) -> List[Item]:
    by_speaker = defaultdict(list)
    for it in items:
        by_speaker[it["speaker"]].append(it)
    picked = rng.choice(np.asarray(speakers, dtype=object), size=len(speakers),
                        replace=True)
    out: List[Item] = []
    for spk in picked:
        out.extend(by_speaker[spk])
    return out


def four_cell_bootstrap(matched: Sequence[Item], shifted: Sequence[Item],
                        n_resamples: int = config.BOOTSTRAP_RESAMPLES,
                        seed: int = 0) -> Dict[str, object]:
    """Point estimates and percentile CIs for the four cells and three contrasts.

    matched: items for A (clean) and B (codec), same utterances
    shifted: items for C (clean) and D (codec), same utterances
    """
    m_spk = sorted({it["speaker"] for it in matched})
    s_spk = sorted({it["speaker"] for it in shifted})
    if len(m_spk) < 2 or len(s_spk) < 2:
        raise ValueError("need at least two speakers in each accent group")

    point = {
        "A": _evaluate(matched, "clean"),
        "B": _evaluate(matched, "codec"),
        "C": _evaluate(shifted, "clean"),
        "D": _evaluate(shifted, "codec"),
    }
    point["d_acc"] = point["C"] - point["A"]
    point["d_ch"] = point["B"] - point["A"]
    point["d_int"] = (point["D"] - point["B"]) - (point["C"] - point["A"])

    rng = np.random.default_rng(seed)
    draws = {k: [] for k in ("A", "B", "C", "D", "d_acc", "d_ch", "d_int")}
    skipped = 0
    for _ in range(n_resamples):
        # A resample can draw speakers of one label only -- plausible with a
        # small evaluation cap or a skewed cluster -- and EER is undefined
        # there.  Redraw a few times, then skip the draw rather than crash
        # after a training run has already been paid for.
        for _attempt in range(10):
            m = _sample_speakers(matched, m_spk, rng)
            s = _sample_speakers(shifted, s_spk, rng)
            if ({it["label"] for it in m} == {0, 1}
                    and {it["label"] for it in s} == {0, 1}):
                break
        else:
            skipped += 1
            continue
        a = _evaluate(m, "clean")
        b = _evaluate(m, "codec")
        c = _evaluate(s, "clean")
        d = _evaluate(s, "codec")
        draws["A"].append(a)
        draws["B"].append(b)
        draws["C"].append(c)
        draws["D"].append(d)
        draws["d_acc"].append(c - a)
        draws["d_ch"].append(b - a)
        draws["d_int"].append((d - b) - (c - a))

    if not draws["A"]:
        raise ValueError("every bootstrap resample held a single class; the "
                         "evaluation split is too small or too skewed for a "
                         "cluster bootstrap")

    alpha = config.BOOTSTRAP_ALPHA
    out: Dict[str, object] = {
        "point": point,
        "n_resamples": n_resamples,
        "n_resamples_skipped": skipped,
        "n_speakers_matched": len(m_spk),
        "n_speakers_shifted": len(s_spk),
        "n_items_matched": len(matched),
        "n_items_shifted": len(shifted),
        "ci": {},
        "samples": {},
    }
    for k, vals in draws.items():
        arr = np.asarray(vals)
        out["ci"][k] = [float(np.percentile(arr, 100 * alpha / 2)),
                        float(np.percentile(arr, 100 * (1 - alpha / 2)))]
        out["samples"][k] = arr.tolist()
    out["p_d_int_gt_0"] = float(np.mean(np.asarray(draws["d_int"]) > 0))
    return out


def bootstrap_eer(items: Sequence[Item], key: str = "clean",
                  n_resamples: int = config.BOOTSTRAP_RESAMPLES,
                  seed: int = 0) -> Dict[str, object]:
    """Single-cell CI, used for the per-dataset breakdown."""
    speakers = sorted({it["speaker"] for it in items})
    if len(speakers) < 2:
        raise ValueError("need at least two speakers")
    rng = np.random.default_rng(seed)
    point = _evaluate(items, key)
    draws = []
    for _ in range(n_resamples):
        sample = _sample_speakers(items, speakers, rng)
        draws.append(_evaluate(sample, key))
    arr = np.asarray(draws)
    return {
        "point": point,
        "ci": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
        "n_speakers": len(speakers),
    }
