"""The instrument-check decision rule, tested without a corpus."""
from __future__ import annotations

import unittest

import synth  # noqa: F401  (inserts the package root on sys.path)

from py import instrument


class VerdictTests(unittest.TestCase):
    def test_within_tolerance_passes(self):
        v = instrument.verdict_for(2.5, 0.83)
        self.assertEqual(v["verdict"], "PASS")
        self.assertAlmostEqual(v["delta"], 1.67, places=6)

    def test_exactly_at_tolerance_still_passes(self):
        # The pre-registered rule is a discrepancy *no larger than* 3 points.
        self.assertEqual(instrument.verdict_for(3.83, 0.83)["verdict"], "PASS")

    def test_beyond_tolerance_fails(self):
        v = instrument.verdict_for(30.0, 0.83)
        self.assertEqual(v["verdict"], "FAIL")
        self.assertIn("must stop", v["reason"])

    def test_better_than_published_also_counts_as_a_discrepancy(self):
        # 0 % EER against a published 0.83 % is a 0.83-point gap, not a pass
        # by default: the rule bounds |delta|, not (measured - published).
        v = instrument.verdict_for(0.0, 0.83)
        self.assertAlmostEqual(v["delta"], -0.83, places=6)
        self.assertEqual(v["verdict"], "PASS")

    def test_split_of_returns_the_partition(self):
        from py.manifests import Record
        r = Record(utt_id="asvspoof2019_la/eval/LA_E_1", path="x", label=0,
                   speaker="s")
        self.assertEqual(instrument.manifests.split_of(r), "eval")


if __name__ == "__main__":
    unittest.main()
