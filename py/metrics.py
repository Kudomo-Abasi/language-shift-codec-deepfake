"""Detection metrics.

All functions take *scores where higher means more likely spoof* and binary
labels (1 = spoof).  EER is reported in percent throughout the thesis, so the
functions return percentages, not fractions.
"""
from __future__ import annotations

from typing import Dict

import numpy as np


def _check(scores: np.ndarray, labels: np.ndarray) -> None:
    if len(scores) != len(labels):
        raise ValueError("scores and labels differ in length")
    if len(np.unique(labels)) < 2:
        raise ValueError("EER needs both classes")


def eer(scores, labels) -> float:
    """Equal error rate in percent."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    _check(scores, labels)

    order = np.argsort(scores)[::-1]
    scores, labels = scores[order], labels[order]
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())

    # Sweep the threshold after each score group.
    unique_idx = np.where(np.diff(scores))[0]
    thresholds = np.r_[unique_idx, len(scores) - 1]
    far, frr = [], []
    tp = fp = 0
    prev = 0
    for idx in thresholds:
        block = labels[prev:idx + 1]
        tp += int((block == 1).sum())
        fp += int((block == 0).sum())
        prev = idx + 1
        far.append(fp / max(n_neg, 1))
        frr.append(1.0 - tp / max(n_pos, 1))
    far = np.asarray(far)
    frr = np.asarray(frr)
    i = int(np.argmin(np.abs(far - frr)))
    return float(100.0 * (far[i] + frr[i]) / 2.0)


def auc(scores, labels) -> float:
    """Area under the ROC curve, rank-based (ties get average ranks)."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    _check(scores, labels)
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    # Average ranks for ties.
    sorted_scores = scores[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            avg = (i + 1 + j + 1) / 2.0
            ranks[order[i:j + 1]] = avg
        i = j + 1
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    rank_sum = float(ranks[labels == 1].sum())
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / max(n_pos * n_neg, 1)


def min_tdcf(scores, labels, p_target: float = 0.05, c_miss: float = 1.0,
             c_fa: float = 10.0) -> float:
    """Normalised minimum tandem DCF (simplified ASVspoof cost model).

    The full ASVspoof t-DCF also folds in an ASV-only and a CM-only system;
    this version normalises by the cheaper of the two cost coefficients, so
    1.0 is the trivial baseline.  It is reported as a secondary metric only.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    _check(scores, labels)
    p_spoof = 1.0 - p_target
    c1 = c_miss * p_target
    c2 = c_fa * p_spoof
    norm = min(c1, c2)

    order = np.argsort(scores)[::-1]
    scores, labels = scores[order], labels[order]
    n_pos = max(int((labels == 1).sum()), 1)
    n_neg = max(int((labels == 0).sum()), 1)
    # The trivial operating point flags nothing as spoof (P_miss = 1,
    # P_fa = 0), whose normalised cost is exactly c1 / norm = 1. The sweep
    # below starts with the top score group already flagged, so without this
    # line a detector whose top scores include bona fide audio (common after
    # the codec, where many scores tie at 1.0) reported a minimum above 1,
    # which is not a minimum. Review 2 (2026-12-20), item 6.
    best = c1 / max(norm, 1e-12)
    tp = fp = 0
    prev = 0
    unique_idx = np.where(np.diff(scores))[0]
    for idx in np.r_[unique_idx, len(scores) - 1]:
        block = labels[prev:idx + 1]
        tp += int((block == 1).sum())
        fp += int((block == 0).sum())
        prev = idx + 1
        p_miss = 1.0 - tp / n_pos
        p_fa = fp / n_neg
        best = min(best, (c1 * p_miss + c2 * p_fa) / max(norm, 1e-12))
    return float(best)


def all_metrics(scores, labels) -> Dict[str, float]:
    return {
        "eer": eer(scores, labels),
        "auc": auc(scores, labels),
        "min_tdcf": min_tdcf(scores, labels),
        "n": int(len(labels)),
        "n_spoof": int(np.sum(np.asarray(labels) == 1)),
        "n_bona": int(np.sum(np.asarray(labels) == 0)),
    }
