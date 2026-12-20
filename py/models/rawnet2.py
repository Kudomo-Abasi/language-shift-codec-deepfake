"""RawNet2-style end-to-end detector (Tak et al., 2021).

Sinc front-end -> residual convolutional stack -> GRU -> temporal attention.
The GRU is what distinguishes it from AASIST here: it models short-range
temporal dependence, so if a codec destroys a cue that only one of the two
architectures relies on, the four-cell design will show it as an
architecture x channel interaction.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .aasist import SincConv1d


class ResBlock(nn.Module):
    def __init__(self, channels: int, first: bool = False):
        super().__init__()
        self.first = first
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(channels)
        self.shortcut = nn.Identity() if first else nn.Conv1d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.leaky_relu(self.bn1(self.conv1(x)), 0.3)
        h = self.bn2(self.conv2(h))
        return F.leaky_relu(h + self.shortcut(x), 0.3)


class RawNet2(nn.Module):
    def __init__(self, n_classes: int = 2, hidden: int = 64):
        super().__init__()
        self.front = SincConv1d(out_channels=32, kernel_size=251, stride=8)
        self.bn_front = nn.BatchNorm1d(32)
        self.pool = nn.MaxPool1d(8)
        self.blocks = nn.Sequential(*[
            ResBlock(32) for _ in range(4)
        ])
        self.gru = nn.GRU(32, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.att = nn.Linear(hidden * 2, 1)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        if wave.dim() == 2:
            wave = wave.unsqueeze(1)
        x = self.front(wave)
        x = self.pool(F.leaky_relu(self.bn_front(x), 0.3))
        x = self.blocks(x)
        x = x.transpose(1, 2)                 # (B, T, C)
        h, _ = self.gru(x)                    # (B, T, 2H)
        w = self.att(h).softmax(dim=1)
        pooled = (w * h).sum(dim=1)
        return self.head(pooled)


if __name__ == "__main__":
    m = RawNet2()
    print(m(torch.randn(2, 64_000)).shape, sum(p.numel() for p in m.parameters()))
