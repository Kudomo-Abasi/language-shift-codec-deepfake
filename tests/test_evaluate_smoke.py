from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import synth
import torch

from py import evaluate, manifests
from py.models import build_model


class EvaluateSmokeTest(unittest.TestCase):
    def test_four_cell_pipeline_runs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            matched, shifted = [], []
            for group, bucket in (("en", matched), ("de", shifted)):
                for i in range(2):
                    for j in range(4):
                        path = synth.make_wav(
                            root / group / f"spk{i}" / f"u{i}_{j}.wav",
                            seconds=0.5, freq=180 + 10 * i + j)
                        bucket.append(manifests.Record(
                            utt_id=f"{group}_{i}_{j}", path=str(path),
                            label=j % 2, speaker=f"{group}_spk{i}",
                            lang=group, dataset=group))

            model = build_model("lcnn")
            result = evaluate.evaluate_four_cell(
                model, matched, shifted, torch.device("cpu"),
                codec="g711_alaw", n_resamples=10, seed=0,
            )
            self.assertIn("gate", result)
            self.assertEqual(set(result["metrics"]), {"A", "B", "C", "D"})
            self.assertIn(result["gate"]["verdict"],
                          {"GO", "NO-GO", "INCONCLUSIVE"})
            self.assertEqual(result["n_matched_utterances"], 8)
            self.assertEqual(result["n_shifted_utterances"], 8)


if __name__ == "__main__":
    unittest.main()
