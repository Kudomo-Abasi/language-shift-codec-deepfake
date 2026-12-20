"""A fine-tuned Wav2Vec2 baseline for ASVspoof 2019 LA.

The self-supervised baseline the advisor's F-2 row asks for: a pre-trained
speech encoder (facebook/wav2vec2-base) with its transformer fine-tuned and a
mean-pooled linear head over the frame states.  The convolutional feature
extractor stays frozen, which is the standard cheap fine-tune and roughly
halves the MPS memory of training every weight.

Input is a batch of raw 16 kHz waveforms, ``(B, samples)``; the loader crops
or pads to 4 s, so ``samples`` is config.CROP_SAMPLES.
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn

from .. import config


def trainable_layers() -> int:
    return int(os.environ.get("WAV2VEC2_TRAINABLE_LAYERS", "2"))


class Wav2Vec2ASV(nn.Module):
    def __init__(self, n_classes: int = 2, layers: int = 2,
                 pretrained: str = "facebook/wav2vec2-base"):
        super().__init__()
        from transformers import Wav2Vec2Model

        self.encoder = Wav2Vec2Model.from_pretrained(pretrained)
        self.encoder.feature_extractor._freeze_parameters()
        # Only the last ``layers`` transformer blocks are fine-tuned.  A full
        # fine-tune needs ~5 GB of MPS memory at batch 8 on this 8 GB machine
        # and pushes it into swap (measured 2026-12-08), which is the crash
        # path this box does not survive; the frozen backbone pass stores no
        # activations, so the same batch costs a third of that.
        self.layers = layers
        for block in self.encoder.encoder.layers[:-layers]:
            for p in block.parameters():
                p.requires_grad = False
        for name in ("feature_projection", "pos_conv_embed", "layer_norm"):
            module = getattr(self.encoder.encoder, name, None)
            for p in module.parameters() if module is not None else ():
                p.requires_grad = False
        hidden = self.encoder.config.hidden_size
        self.head = nn.Sequential(
            nn.Linear(hidden, 128), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )
        self.samples = config.CROP_SAMPLES

    def _pad(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] < self.samples:
            pad = self.samples - x.shape[-1]
            x = torch.nn.functional.pad(x, (0, pad))
        return x[..., :self.samples]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = self._pad(x.float())
        # Some MPS builds route the mask/layer-norm path through weights the
        # encoder expects on the same device; keep everything in one graph.
        out = self.encoder(x, return_dict=True).last_hidden_state
        return self.head(out.mean(dim=1))


def build_wav2vec2() -> Wav2Vec2ASV:
    return Wav2Vec2ASV(layers=trainable_layers())


__all__ = ["Wav2Vec2ASV", "build_wav2vec2", "trainable_layers"]
