"""A compact log-mel CNN.

This is the detector the pilot actually uses.  AASIST is kept as the
pre-registered architecture, but on this corpus its validation EER never fell
below 30 % while a linear classifier on mean log-mel features reached 15 %, so
the bottleneck was the detector, not the data.  A CNN over the same cached
log-mel features is both stronger and much cheaper to train on an 8 GB laptop.

Input is ``(B, 1, N_MELS, frames)``; ``forward`` also accepts ``(B, N_MELS,
frames)`` so the loader can hand it a mel directly.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..features import N_MELS


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class MelCNN(nn.Module):
    def __init__(self, n_classes: int = 2):
        super().__init__()
        self.body = nn.Sequential(
            _block(1, 32),
            _block(32, 64),
            _block(64, 128),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # A raw waveform in, a mel out: only used by the shape tests and by
        # ad-hoc inference.  Training and evaluation feed cached features, so
        # this branch never runs in a reported experiment.
        if x.dim() == 2 and x.shape[-1] > 4096:
            from ..features import log_mel
            import numpy as np
            mels = [log_mel(w.detach().cpu().numpy()) for w in x]
            n = min(m.shape[1] for m in mels)
            x = torch.from_numpy(np.stack([m[:, :n] for m in mels])).to(x.device)
        if x.dim() == 3:
            x = x.unsqueeze(1)
        h = self.body(x)
        avg = F.adaptive_avg_pool2d(h, 1).flatten(1)
        mx = F.adaptive_max_pool2d(h, 1).flatten(1)
        return self.head(torch.cat([avg, mx], dim=1))


def build_melcnn() -> MelCNN:
    return MelCNN()


__all__ = ["MelCNN", "build_melcnn", "N_MELS"]
