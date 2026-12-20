from __future__ import annotations

import unittest

import numpy as np

from py import data_audio


class RawBoostTests(unittest.TestCase):
    """The augmentation exists so the detector meets attacks it never saw.

    It must actually perturb the waveform, keep its length, and stay finite —
    a silent no-op would make a training run look augmented in its config
    while training on clean audio.
    """

    def setUp(self):
        self.wave = np.sin(np.linspace(0.0, 100.0, 64_000)).astype(np.float32)

    def test_all_components_perturb_the_waveform(self):
        out = data_audio.rawboost(self.wave, np.random.default_rng(0), prob=1.0)
        self.assertEqual(out.shape, self.wave.shape)
        self.assertTrue(np.isfinite(out).all())
        self.assertGreater(float(np.abs(out - self.wave).mean()), 1e-3)

    def test_it_fires_on_most_samples_at_half_probability(self):
        changed = sum(
            float(np.abs(data_audio.rawboost(
                self.wave, np.random.default_rng(s)) - self.wave).mean()) > 1e-6
            for s in range(40)
        )
        self.assertGreater(changed, 20)

    def test_empty_waveform_is_returned_unchanged(self):
        out = data_audio.rawboost(np.zeros(0, dtype=np.float32),
                                  np.random.default_rng(0))
        self.assertEqual(len(out), 0)


if __name__ == "__main__":
    unittest.main()
