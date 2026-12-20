"""LCNN with max-feature-map activations (Lavrentyeva et al., 2016).

Operates on a log-magnitude STFT and is the classical anti-spoofing
baseline: cheap, stable, and a useful second opinion against a
waveform-domain model.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MFM(nn.Module):
    """Max-feature-map: channel-wise max of two halves."""

    def __init__(self, channels: int):
        super().__init__()
        self.half = channels // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x[:, : self.half], x[:, self.half:]
        return torch.max(a, b)


class ConvMFM(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3,
                 stride: int = 1, pool: int = 2):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=kernel // 2)
        self.bn = nn.BatchNorm2d(out_ch)
        self.mfm = MFM(out_ch)
        self.pool = nn.MaxPool2d(pool) if pool > 1 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.mfm(self.bn(self.conv(x))))


class LCNN(nn.Module):
    def __init__(self, n_fft: int = 512, hop_length: int = 160,
                 win_length: int = 400, n_classes: int = 2):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.register_buffer("window", torch.hann_window(win_length))

        self.blocks = nn.Sequential(
            ConvMFM(1, 64),
            ConvMFM(32, 128),
            ConvMFM(64, 128),
            ConvMFM(64, 128),
            ConvMFM(64, 128),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
            nn.Linear(64, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, n_classes),
        )

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        if wave.dim() == 1:
            wave = wave.unsqueeze(0)
        spec = torch.stft(
            wave, n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.win_length, window=self.window,
            center=True, return_complex=True,
        )
        x = torch.log1p(spec.abs())  # (B, F, T)
        x = x.unsqueeze(1)           # (B, 1, F, T)
        x = self.blocks(x)
        return self.head(x)


if __name__ == "__main__":
    m = LCNN()
    print(m(torch.randn(2, 64_000)).shape, sum(p.numel() for p in m.parameters()))
