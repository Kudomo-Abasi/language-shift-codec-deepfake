"""The mel cache must never hand back a partially written array.

On 2026-10-22 a run was killed mid-feature-write and the next run crashed in a
DataLoader worker with `cannot reshape array of size 0 into shape (64,247)`:
`np.save` had left a zero-byte file and `dst.exists()` called it a cache hit.
These tests pin the two halves of the fix -- a wrecked file is not a hit, and a
completed write leaves nothing behind for a reader to find half-finished.
"""
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from py import features


class TestCacheHit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_missing_file_is_not_a_hit(self):
        self.assertFalse(features._cache_hit(self.dir / "nope.npy"))

    def test_zero_byte_file_is_not_a_hit_and_is_removed(self):
        dst = self.dir / "empty.npy"
        dst.write_bytes(b"")
        self.assertFalse(features._cache_hit(dst))
        self.assertFalse(dst.exists(), "the wreckage should be cleared")

    def test_file_without_an_npy_header_is_not_a_hit(self):
        dst = self.dir / "junk.npy"
        dst.write_bytes(b"x" * 4096)
        self.assertFalse(features._cache_hit(dst))
        self.assertFalse(dst.exists())

    def test_whole_array_is_a_hit(self):
        dst = self.dir / "good.npy"
        np.save(dst, np.zeros((64, 247), dtype=np.float16))
        self.assertTrue(features._cache_hit(dst))
        self.assertEqual(np.load(dst).shape, (64, 247))


class TestAtomicWrite(unittest.TestCase):
    def test_cached_mel_leaves_exactly_one_file_and_reuses_it(self):
        try:
            import soundfile as sf
        except ImportError:  # pragma: no cover - soundfile is a run dependency
            self.skipTest("soundfile not installed")
        with tempfile.TemporaryDirectory() as d:
            wav = Path(d) / "a.wav"
            sf.write(wav, np.random.RandomState(0).randn(16000) * 0.1, 16000,
                     subtype="PCM_16")
            cache = Path(d) / "mel"
            first = features.cached_mel(wav, cache_dir=cache)
            self.assertEqual(np.load(first).shape[0], features.N_MELS)
            self.assertEqual([p.name for p in cache.iterdir()],
                             [first.name], "a temporary file was left behind")
            second = features.cached_mel(wav, cache_dir=cache)
            self.assertEqual(first, second)
            self.assertEqual(first.stat().st_mtime_ns,
                             second.stat().st_mtime_ns,
                             "the second call recomputed instead of hitting")


if __name__ == "__main__":
    unittest.main()
