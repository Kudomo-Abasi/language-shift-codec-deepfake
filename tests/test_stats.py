from __future__ import annotations

import unittest

import numpy as np

import synth  # noqa: F401

from py import gate, metrics, stats


def _items(n_speakers: int, per_speaker: int, clean_shift: float,
           codec_noise: float, seed: int = 0, prefix: str = "s"):
    """Clean scores separate the classes; codec adds group-specific noise.

    EER depends on separation, not on a constant offset, so degradation is
    modelled as added noise and a constant shift would leave EER unchanged.
    """
    rng = np.random.default_rng(seed)
    items = []
    for i in range(n_speakers):
        for j in range(per_speaker):
            label = j % 2
            clean = rng.normal(1.0 if label else 0.0, 0.5) + clean_shift
            codec = clean + rng.normal(0.0, 0.5 + codec_noise)
            items.append({
                "speaker": f"{prefix}{i}", "utt_id": f"{prefix}{i}_{j}",
                "label": label, "clean": float(clean), "codec": float(codec),
            })
    return items


class MetricTests(unittest.TestCase):
    def test_eer_perfect_is_zero(self):
        self.assertAlmostEqual(metrics.eer([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]), 0.0)

    def test_eer_random_is_near_fifty(self):
        rng = np.random.default_rng(0)
        scores = rng.random(4000)
        labels = rng.integers(0, 2, 4000)
        self.assertAlmostEqual(metrics.eer(scores, labels), 50.0, delta=4.0)

    def test_auc_bounds(self):
        self.assertAlmostEqual(metrics.auc([0.1, 0.9], [0, 1]), 1.0)
        self.assertAlmostEqual(metrics.auc([0.9, 0.1], [0, 1]), 0.0)

    def test_all_metrics_keys(self):
        m = metrics.all_metrics([0.1, 0.9, 0.4, 0.6], [0, 1, 0, 1])
        self.assertEqual(set(m), {"eer", "auc", "min_tdcf", "n", "n_spoof", "n_bona"})


class BootstrapTests(unittest.TestCase):
    def test_interval_contains_point(self):
        matched = _items(10, 10, 0.0, 0.5, prefix="m")
        shifted = _items(10, 10, 0.0, 0.5, seed=1, prefix="s")
        out = stats.four_cell_bootstrap(matched, shifted, n_resamples=80, seed=0)
        self.assertLessEqual(out["ci"]["d_acc"][0], out["point"]["d_acc"])
        self.assertGreaterEqual(out["ci"]["d_acc"][1], out["point"]["d_acc"])
        lo, hi = out["ci"]["d_int"]
        self.assertLessEqual(lo, out["point"]["d_int"])
        self.assertGreaterEqual(hi, out["point"]["d_int"])

    def test_detects_large_interaction(self):
        # codec hurts the shifted group much more than the matched group
        matched = _items(12, 10, 0.0, 0.2, prefix="m")
        shifted = _items(12, 10, 0.0, 2.5, seed=1, prefix="s")
        out = stats.four_cell_bootstrap(matched, shifted, n_resamples=120, seed=0)
        self.assertGreater(out["point"]["d_int"], 1.0)


class GateTests(unittest.TestCase):
    def test_go(self):
        boot = {
            "point": {"d_acc": 1.0, "d_ch": 2.0, "d_int": 6.0},
            "ci": {"d_int": [2.0, 10.0]},
        }
        self.assertEqual(gate.decide(boot)["verdict"], "GO")

    def test_no_go(self):
        boot = {
            "point": {"d_acc": 3.0, "d_ch": 4.0, "d_int": 0.5},
            "ci": {"d_int": [-1.0, 2.0]},
        }
        self.assertEqual(gate.decide(boot)["verdict"], "NO-GO")

    def test_inconclusive_when_ci_crosses_zero(self):
        boot = {
            "point": {"d_acc": 1.0, "d_ch": 1.0, "d_int": 7.0},
            "ci": {"d_int": [-0.5, 12.0]},
        }
        self.assertEqual(gate.decide(boot)["verdict"], "INCONCLUSIVE")


class MinTdcfBound(unittest.TestCase):
    """Review 2, item 6: the normalised minimum can never exceed the trivial
    system that flags nothing, whose cost is 1."""

    def test_saturated_scores_do_not_exceed_one(self):
        # every bona fide and every spoof utterance tied at 1.0, the shape
        # the codec cells produce: the only swept point flags everything
        scores = [1.0] * 20
        labels = [0] * 10 + [1] * 10
        self.assertLessEqual(metrics.min_tdcf(scores, labels), 1.0)

    def test_bona_fide_on_top_does_not_exceed_one(self):
        scores = [0.99, 0.98, 0.2, 0.1]
        labels = [0, 0, 1, 1]
        self.assertAlmostEqual(metrics.min_tdcf(scores, labels), 1.0)

    def test_perfect_separation_is_zero(self):
        self.assertAlmostEqual(metrics.min_tdcf([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]), 0.0)


if __name__ == "__main__":
    unittest.main()
