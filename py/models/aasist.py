"""A compact AASIST-style detector.

The architecture follows the published AASIST (Jung et al., ICASSP 2022):
a parametric sinc front-end, residual convolutional encoders, graph
attention over frame nodes, and attentive statistics pooling.  It is
deliberately smaller than the reference implementation (which uses a
two-branch spectro-temporal encoder) because the thesis compares *conditions*
rather than chasing a leaderboard, and a small model trains three seeds per
cell inside the compute budget.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _mel(freq: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + freq / 700.0)


def _pool_to_nodes(x: torch.Tensor, n_nodes: int) -> torch.Tensor:
    """Average-pool ``(B, C, T)`` down to ``(B, C, n_nodes)``.

    MPS has no adaptive_avg_pool1d kernel when ``T`` is not a multiple of
    ``n_nodes``, so the segments are made uniform by padding the tail.  Every
    crop this project produces is 64 000 samples and 64 000 / 128 = 500, so
    the padding is zero and the result is identical to adaptive pooling.
    """
    b, c, t = x.shape
    k = (t + n_nodes - 1) // n_nodes
    pad = k * n_nodes - t
    if pad:
        x = F.pad(x, (0, pad))
    return x.reshape(b, c, n_nodes, k).mean(dim=-1)


class SincConv1d(nn.Module):
    """Band-pass filterbank applied directly to the waveform."""

    def __init__(self, out_channels: int = 32, kernel_size: int = 128,
                 sample_rate: int = 16_000, stride: int = 4):
        super().__init__()
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.sample_rate = sample_rate

        n = out_channels + 1
        low = torch.linspace(0.0, _mel(torch.tensor(sample_rate / 2.0)).item(), n)
        low = 700.0 * (10.0 ** (low / 2595.0) - 1.0)
        band = (low[1:] - low[:-1]) / sample_rate
        low = low[:-1] / sample_rate
        self.register_buffer("low_hz", low)
        self.register_buffer("band_hz", band)

        n_taps = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2.0
        self.register_buffer("n_taps", n_taps)

        # The filters depend only on the band layout, so they are built once on
        # the CPU and carried as a buffer.  Recomputing them in forward() is
        # both wasted work and unsupported on MPS, where torch.sinc has no
        # kernel -- this keeps the detector runnable on an Apple GPU.
        with torch.no_grad():
            self.register_buffer("filters", self._filters())

    def _filters(self) -> torch.Tensor:
        low = torch.clamp(self.low_hz, 1e-4, 0.5 - 1e-4)
        high = torch.clamp(self.low_hz + self.band_hz, 1e-4, 0.5 - 1e-4)
        t = self.n_taps
        f1 = 2 * low.unsqueeze(1)
        f2 = 2 * high.unsqueeze(1)
        filters = (f1 * torch.sinc(f1 * t) - f2 * torch.sinc(f2 * t))
        window = torch.hann_window(self.kernel_size, device=filters.device)
        filters = filters * window
        filters = filters / (filters.abs().sum(dim=1, keepdim=True) + 1e-8)
        return filters.unsqueeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, T)
        x = F.pad(x, (self.kernel_size // 2, self.kernel_size // 2), mode="reflect")
        return F.conv1d(x, self.filters, stride=self.stride)


class ResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, 3, padding=1),
            nn.BatchNorm1d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x + self.body(x))


class GraphAttention(nn.Module):
    """Single-head self-attention over frame nodes."""

    def __init__(self, dim: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, D)
        b, n, d = x.shape
        qkv = self.qkv(x).view(b, n, 3, self.n_heads, d // self.n_heads)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = [t.transpose(1, 2) for t in (q, k, v)]  # (B, H, N, d_h)
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(d // self.n_heads)
        attn = self.dropout(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(b, n, d)
        return x + self.out(out)


class AttentiveStatsPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.att = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.att(x).softmax(dim=1)
        mean = (w * x).sum(dim=1)
        var = (w * (x - mean.unsqueeze(1)) ** 2).sum(dim=1)
        return torch.cat([mean, torch.sqrt(var + 1e-6)], dim=1)


class AASIST(nn.Module):
    def __init__(self, n_nodes: int = 128, n_classes: int = 2):
        super().__init__()
        self.front = SincConv1d(out_channels=32, kernel_size=128, stride=4)
        self.enc1 = nn.Sequential(
            nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.GELU(),
            nn.MaxPool1d(4),
        )
        self.res = nn.Sequential(*[ResBlock(64, d) for d in (1, 2, 2, 4)])
        self.pool_nodes = n_nodes
        self.gat = nn.Sequential(GraphAttention(64), GraphAttention(64))
        self.stats = AttentiveStatsPool(64)
        self.head = nn.Sequential(
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, n_classes),
        )

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        if wave.dim() == 2:
            wave = wave.unsqueeze(1)
        x = self.front(wave)
        x = self.enc1(x)
        x = self.res(x)
        x = _pool_to_nodes(x, self.pool_nodes).transpose(1, 2)  # (B, N, 64)
        x = self.gat(x)
        x = self.stats(x)
        return self.head(x)


if __name__ == "__main__":
    m = AASIST()
    y = m(torch.randn(2, 64_000))
    print(y.shape, sum(p.numel() for p in m.parameters()))
