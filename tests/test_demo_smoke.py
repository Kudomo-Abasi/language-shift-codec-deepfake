"""The demo must score through the evaluation pipeline, not a lookalike.

The first version of demo/server.py read the waveform directly and skipped the
loudness normalisation, which turned every bona-fide file into a confident
fake.  Nothing raised; the page just lied.  These tests keep that from coming
back: they score a real file both ways and require the demo to match
py.evaluate.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "demo"))

CHECKPOINT = ROOT / "results" / "pilot" / "melcnn" / "g711_alaw" / "train_melcnn_s0" / "best.pt"
SAMPLE_DIR = ROOT / "data" / "mlaad_tiny"


def _sample():
    for p in sorted(SAMPLE_DIR.rglob("*.wav")):
        return p
    return None


@unittest.skipIf(not CHECKPOINT.exists(), "no trained checkpoint on this machine")
@unittest.skipIf(_sample() is None, "no local MLAAD-tiny audio")
class DemoSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import server  # noqa: F401  (demo/server.py on sys.path)
        cls.server = server
        cls.detectors = server.Detectors(seed=0)
        cls.wav = _sample()

    def test_scores_are_probabilities(self):
        scores = self.detectors.score(self.wav)
        self.assertEqual(set(scores), {"melcnn", "lcnn", "rawnet2"})
        for name, value in scores.items():
            self.assertGreaterEqual(value, 0.0, name)
            self.assertLessEqual(value, 1.0, name)

    def test_demo_matches_the_evaluator(self):
        """Same file, same model, same number — the demo adds no preprocessing."""
        from py.evaluate import score_records
        from py.manifests import Record
        rec = Record(utt_id="demo", path=str(self.wav), label=0,
                     speaker="demo", lang="en")
        own = self.detectors.score(self.wav)["melcnn"]
        direct = score_records(self.detectors.nets["melcnn"], [rec],
                               self.detectors.device, feature="mel")["demo"]["score"]
        self.assertAlmostEqual(own, direct, places=5)

    def test_sample_selection_is_balanced_and_real(self):
        picks = self.server.sample_rows(limit=12)
        self.assertTrue(picks, "no samples selected")
        self.assertGreaterEqual(len({p["label"] for p in picks}), 2,
                                "the sample has only one class")
        for p in picks:
            self.assertTrue(Path(ROOT / p["path"]).exists(), p["path"])


if __name__ == "__main__":
    unittest.main()
