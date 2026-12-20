from __future__ import annotations

import unittest

import synth  # noqa: F401
import torch

from py.models import REGISTRY, build_model
from py.models.summary import model_table


class ModelTests(unittest.TestCase):
    def test_forward_shape_and_parameters(self):
        wave = torch.randn(2, 16_000)  # shorter than training crop is fine
        for name in REGISTRY:
            model = build_model(name)
            out = model(wave)
            self.assertEqual(tuple(out.shape), (2, 2), name)
            n = sum(p.numel() for p in model.parameters())
            self.assertGreater(n, 10_000, name)

    def test_gradients_flow(self):
        model = build_model("aasist")
        out = model(torch.randn(1, 8_000))
        out.sum().backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertGreater(len(grads), 0)

    def test_summary_table(self):
        table = model_table(crop_samples=16_000)
        self.assertEqual(set(table), set(REGISTRY))
        for name, row in table.items():
            self.assertGreater(row["parameters"], 0, name)


if __name__ == "__main__":
    unittest.main()
