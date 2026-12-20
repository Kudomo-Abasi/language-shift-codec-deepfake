from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import synth

from py import manifests
from py.train import train_one


class TrainSmokeTest(unittest.TestCase):
    def test_two_epochs_on_toy_corpus(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            synth.make_toy_corpus(root / "corpus", n_speakers=4,
                                  per_speaker=4, seconds=1.0)
            records = (manifests.scan_mailabs(root / "corpus" / "mailabs")
                       + manifests.scan_mlaad(root / "corpus" / "mlaad"))
            train, val = manifests.split_by_speaker(records, 0.25, seed=0)
            self.assertGreater(len(train), 0)
            self.assertGreater(len(val), 0)

            out = root / "run"
            result = train_one(
                "lcnn", train, val, out, seed=0, epochs=2,
                batch_size=4, lr=1e-3, num_workers=0, device="cpu",
                crop_samples=8_000,
            )
            self.assertTrue((out / "config.json").exists())
            self.assertTrue((out / "metrics.json").exists())
            self.assertEqual(result["config"]["crop_samples"], 8_000)
            self.assertIn("history", result)
            saved = json.loads((out / "metrics.json").read_text())
            self.assertEqual(saved["config"]["model"], "lcnn")


if __name__ == "__main__":
    unittest.main()
