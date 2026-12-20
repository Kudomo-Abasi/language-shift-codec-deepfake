"""Splits: the main design and the pre-registered secondary-gate arms.

The accent arm is only evidence if it differs from the plain arm in the
training data *and nowhere else*.  These tests pin that: the English split is
identical across arms, the German books are partitioned without overlap, and
both arms score the same held-out German books.
"""
import unittest

from py import pilot
from py.manifests import Record


def _records(n_en_books=10, n_de_books=10, per_book=3):
    out = []
    for i in range(n_en_books):
        for j in range(per_book):
            out.append(Record(utt_id=f"en{i}_{j}", path=f"/en/{i}_{j}.wav",
                              label=j % 2, speaker=f"book/en/b{i}",
                              lang="en", generator="g", dataset="d"))
    for i in range(n_de_books):
        for j in range(per_book):
            out.append(Record(utt_id=f"de{i}_{j}", path=f"/de/{i}_{j}.wav",
                              label=j % 2, speaker=f"book/de/b{i}",
                              lang="de", generator="g", dataset="d"))
    return out


class TestArms(unittest.TestCase):
    def test_clean_arm_holds_out_every_german_book(self):
        recs = _records()
        sp = pilot.build_splits(recs, seed=0)
        de_books = {r.speaker for r in recs if r.lang == "de"}
        self.assertEqual({r.speaker for r in sp["shifted"]}, de_books)
        self.assertEqual(sp["arm"], "clean")
        self.assertNotIn("de_train_books", sp)

    def test_accent_arm_partitions_german_books(self):
        recs = _records()
        sp = pilot.build_splits(recs, seed=0, arm="accent")
        de_all = {r.speaker for r in recs if r.lang == "de"}
        de_test = {r.speaker for r in sp["shifted"]}
        de_train = {r.speaker for r in sp["fit"] if r.speaker.startswith("book/de/")}
        self.assertTrue(de_test)
        self.assertTrue(de_train)
        self.assertFalse(de_test & de_train, "a German book is on both sides")
        self.assertEqual(de_test | de_train, de_all)
        self.assertEqual(len(de_test), sp["de_test_books"])
        self.assertEqual(len(de_train), sp["de_train_books"])

    def test_english_split_is_identical_across_arms(self):
        recs = _records()
        clean = pilot.build_splits(recs, seed=0)
        accent = pilot.build_splits(recs, seed=0, arm="accent")
        for key in ("matched", "val"):
            self.assertEqual([r.utt_id for r in clean[key]],
                             [r.utt_id for r in accent[key]],
                             f"{key} changed when only the arm changed")
        en_fit_clean = {r.utt_id for r in clean["fit"] if r.lang == "en"}
        en_fit_accent = {r.utt_id for r in accent["fit"] if r.lang == "en"}
        self.assertEqual(en_fit_clean, en_fit_accent)

    def test_gate_arms_share_the_shifted_cell_and_differ_only_in_fit(self):
        recs = _records()
        plain = pilot.build_splits(recs, seed=0, arm="gate_plain")
        accent = pilot.build_splits(recs, seed=0, arm="accent")
        # Same held-out German books, so C is comparable across arms.
        self.assertEqual([r.utt_id for r in plain["shifted"]],
                         [r.utt_id for r in accent["shifted"]])
        # The only difference is the German training books in the fit set.
        extra = ({r.utt_id for r in accent["fit"]}
                 - {r.utt_id for r in plain["fit"]})
        self.assertTrue(extra)
        self.assertTrue(all(u.startswith("de") for u in extra))
        self.assertEqual(
            {r.utt_id for r in plain["fit"]},
            {r.utt_id for r in accent["fit"] if r.lang == "en"})

    def test_unknown_arm_is_rejected(self):
        with self.assertRaises(ValueError):
            pilot.build_splits(_records(), seed=0, arm="nope")


def _records_spoof_heavy(n_en_books=10, n_de_books=6, per_book=30):
    """A corpus shaped like the real one: spoof-heavy, capped, English-poor.

    ``_records`` gives every class the same pool, so the English spoof pool is
    exhausted by the plain cap and there is nothing left to top up with.  The
    real corpus is not like that (English spoof 7,568 against a 4,000 cap), so
    the size-match tests use a fixture with the same shape.
    """
    out = []
    for prefix, lang, n_books in (("en", "en", n_en_books),
                                  ("de", "de", n_de_books)):
        for i in range(n_books):
            for j in range(per_book):
                out.append(Record(utt_id=f"{prefix}{i}_{j}", path="/x",
                                  label=0 if j % 10 == 0 else 1,
                                  speaker=f"book/{lang}/b{i}", lang=lang,
                                  generator="g", dataset="d"))
    return out


class TestSizeMatch(unittest.TestCase):
    """V4-152: the English-only control at the accent arm's training size."""

    CAP = 140

    def _split(self, arm, seed=0):
        return pilot.build_splits(_records_spoof_heavy(), seed=seed, arm=arm)

    def test_it_reaches_the_accent_arms_size_using_only_english(self):
        plain = self._split("gate_plain")
        accent = self._split("accent")
        fit, info = pilot.size_matched_fit(plain["fit"], plain["de_train"],
                                           per_class=self.CAP, seed=0)
        target = len(pilot.cap_balanced(accent["fit"], self.CAP, seed=0))
        self.assertEqual(len(fit), target)
        self.assertEqual(info["target_n"], target)
        self.assertEqual(info["plain_n"] + info["topped_up"], target)
        self.assertTrue(all(r.lang == "en" for r in fit),
                        "the matched control must stay English-only")

    def test_the_held_out_german_books_are_untouched(self):
        plain = self._split("gate_plain")
        accent = self._split("accent")
        fit, _ = pilot.size_matched_fit(plain["fit"], plain["de_train"],
                                        per_class=self.CAP, seed=0)
        shifted = pilot.cap_balanced(plain["shifted"], self.CAP, seed=0)
        self.assertEqual([r.utt_id for r in shifted],
                         [r.utt_id for r in
                          pilot.cap_balanced(accent["shifted"], self.CAP, seed=0)])
        self.assertFalse({r.speaker for r in fit} & {r.speaker for r in shifted})

    def test_the_top_up_uses_unused_fit_items_only(self):
        plain = self._split("gate_plain")
        base = pilot.cap_balanced(plain["fit"], self.CAP, seed=0)
        fit, info = pilot.size_matched_fit(plain["fit"], plain["de_train"],
                                           per_class=self.CAP, seed=0)
        self.assertGreater(info["topped_up"], 0)
        self.assertEqual(len({r.utt_id for r in fit}), len(fit),
                         "a fit item was counted twice")
        legit = {r.utt_id for r in plain["fit"]}
        self.assertTrue({r.utt_id for r in fit} <= legit,
                        "the top-up drew outside the English fit pool")
        # The base set is a subset of the matched set, so the only difference
        # between the two English arms is the top-up.
        self.assertTrue({r.utt_id for r in base} <= {r.utt_id for r in fit})

    def test_a_short_pool_fails_loudly(self):
        plain = self._split("gate_plain")
        # Ask for far more spoof than the English pool holds.
        with self.assertRaises(RuntimeError):
            pilot.size_matched_fit(plain["fit"], plain["de_train"],
                                   per_class=10_000, seed=0)


if __name__ == "__main__":
    unittest.main()
