from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

import synth
from py import codecs, config


class CodecTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.src = synth.make_wav(self.root / "src.wav", seconds=1.0)

    def tearDown(self):
        self.tmp.cleanup()

    def test_normalise_gives_mono_16k(self):
        out = codecs.normalise_cached(self.src, cache_dir=self.root / "cache")
        samples, sr = codecs.read_wav(out)
        self.assertEqual(sr, config.SAMPLE_RATE)
        self.assertGreater(len(samples), 15_000)

    def test_available_codec_transcode_changes_samples(self):
        available = codecs.available_encoders()
        tested = 0
        for name, ok in available.items():
            if not ok:
                continue
            out = codecs.transcode(self.src, name, cache_dir=self.root / "cache")
            samples, sr = codecs.read_wav(out)
            self.assertEqual(sr, config.SAMPLE_RATE, name)
            self.assertAlmostEqual(len(samples) / sr, 1.0, delta=0.15, msg=name)
            clean, _ = codecs.read_wav(
                codecs.normalise_cached(self.src, cache_dir=self.root / "cache"))
            self.assertGreater(np.abs(samples - clean).mean(), 1e-5, name)
            tested += 1
        self.assertGreater(tested, 0, "no codec encoder available in this ffmpeg")

    def test_packet_loss_zeroes_approximately_the_requested_fraction(self):
        samples = np.ones(16_000, dtype=np.float32)
        out = codecs.apply_packet_loss(samples, 16_000, 0.2, 20, seed=0)
        lost = float((out == 0).mean())
        self.assertGreater(lost, 0.1)
        self.assertLess(lost, 0.35)
        self.assertEqual(len(out), len(samples))

    def test_truncated_cache_entry_is_rebuilt(self):
        """A half-written cache wav must not be read as if it were complete.

        An interrupted run used to leave a truncated file under the final
        name; ``dst.exists()`` then accepted it forever and training died on
        an EOFError far from the cause.
        """
        cache = self.root / "cache" / "clean"
        out = codecs.normalise_cached(self.src, cache_dir=cache)
        good = out.read_bytes()
        out.write_bytes(good[: 44 + (len(good) - 44) // 2])  # header, half data
        with self.assertRaises(Exception):
            codecs.read_wav(out)
        rebuilt = codecs.normalise_cached(self.src, cache_dir=cache)
        samples, sr = codecs.read_wav(rebuilt)
        self.assertEqual(sr, config.SAMPLE_RATE)
        self.assertGreater(len(samples), 15_000)

    def test_cache_is_reused(self):
        available = codecs.available_encoders()
        name = next((k for k, v in available.items() if v), None)
        if name is None:
            self.skipTest("no codec encoder available")
        first = codecs.transcode(self.src, name, cache_dir=self.root / "cache")
        second = codecs.transcode(self.src, name, cache_dir=self.root / "cache")
        self.assertEqual(first, second)

    def test_unknown_codec_raises(self):
        with self.assertRaises(ValueError):
            codecs.transcode(self.src, "not_a_codec", cache_dir=self.root / "cache")


if __name__ == "__main__":
    unittest.main()
