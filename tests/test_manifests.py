from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import synth  # noqa: F401  (inserts the package root on sys.path)

from py import manifests


class ScannerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_mlaad_labels_every_file_as_spoof(self):
        synth.make_wav(self.root / "mlaad" / "de" / "a.wav")
        synth.make_wav(self.root / "mlaad" / "fr" / "b.wav")
        recs = manifests.scan_mlaad(self.root / "mlaad")
        self.assertEqual(len(recs), 2)
        self.assertTrue(all(r.label == 1 for r in recs))
        self.assertEqual({r.lang for r in recs}, {"de", "fr"})

    def test_mailabs_labels_bona_fide(self):
        synth.make_wav(self.root / "mailabs" / "en" / "spk1" / "a.wav")
        recs = manifests.scan_mailabs(self.root / "mailabs")
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].label, 0)
        self.assertEqual(recs[0].lang, "en")

    def test_vctk_reads_accent_metadata(self):
        synth.make_wav(self.root / "vctk" / "wav48" / "p225" / "p225_001.wav")
        (self.root / "vctk" / "speaker-info.txt").write_text(
            "ID AGE GENDER ACCENTS REGION COMMENT\n"
            "p225 23 F English Southern\n"
        )
        recs = manifests.scan_vctk(self.root / "vctk")
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].accent, "English")

    def test_wavefake_records_generator(self):
        synth.make_wav(self.root / "wavefake" / "hifigan" / "a.wav")
        recs = manifests.scan_wavefake(self.root / "wavefake")
        self.assertEqual(recs[0].generator, "hifigan")
        self.assertEqual(recs[0].label, 1)

    def test_missing_corpus_returns_empty(self):
        self.assertEqual(manifests.scan_mlaad(self.root / "absent"), [])

    def test_speaker_disjoint_split(self):
        recs = []
        for i in range(10):
            for j in range(3):
                recs.append(manifests.Record(f"u{i}_{j}", f"/x/{i}_{j}.wav",
                                             j % 2, f"spk{i}", "en"))
        train, test = manifests.split_by_speaker(recs, test_fraction=0.3, seed=0)
        self.assertFalse({r.speaker for r in train} & {r.speaker for r in test})
        self.assertEqual(len(train) + len(test), len(recs))

    def test_stratified_split_keeps_every_group_in_test(self):
        # 30 speakers in one group and 6 in the other: unstratified, a 20 %
        # hold-out can take 7 speakers and miss the small group entirely.
        recs = []
        for i in range(30):
            recs.append(manifests.Record(f"a{i}", "/x", 0, f"sa{i}", "en", "English"))
        for i in range(6):
            recs.append(manifests.Record(f"b{i}", "/x", 0, f"sb{i}", "en", "Scottish"))
        train, test = manifests.split_by_speaker(
            recs, test_fraction=0.2, seed=0,
            stratify=lambda r: r.accent)
        self.assertFalse({r.speaker for r in train} & {r.speaker for r in test})
        self.assertEqual(len(train) + len(test), len(recs))
        self.assertEqual({r.accent for r in test}, {"English", "Scottish"})
        self.assertEqual({r.accent for r in train}, {"English", "Scottish"})

    def test_stratified_split_is_deterministic(self):
        recs = [manifests.Record(f"u{i}", "/x", 0, f"s{i}", "en",
                                 "English" if i % 2 else "American")
                for i in range(20)]
        a = manifests.split_by_speaker(recs, 0.25, seed=3,
                                       stratify=lambda r: r.accent)
        b = manifests.split_by_speaker(recs, 0.25, seed=3,
                                       stratify=lambda r: r.accent)
        self.assertEqual([r.utt_id for r in a[1]], [r.utt_id for r in b[1]])

    def test_four_cell_partitions_without_overlap(self):
        matched = [manifests.Record(f"m{i}", "/x", 1, f"ms{i}", "en")
                   for i in range(4)]
        shifted = [manifests.Record(f"s{i}", "/x", 1, f"ss{i}", "de")
                   for i in range(4)]
        cells = manifests.four_cell_assignment(matched + shifted, ["en"])
        self.assertEqual(len(cells["A"]), 4)
        self.assertEqual(len(cells["B"]), 4)
        self.assertEqual(len(cells["C"]), 4)
        self.assertEqual(len(cells["D"]), 4)
        self.assertEqual({r.utt_id for r in cells["A"]},
                         {r.utt_id for r in cells["B"]})
        self.assertEqual({r.utt_id for r in cells["C"]},
                         {r.utt_id for r in cells["D"]})

    def test_validate_reports_missing_files(self):
        recs = [manifests.Record("u", "/nonexistent.wav", 0, "s1"),
                manifests.Record("v", "/nonexistent2.wav", 1, "s2")]
        problems = manifests.validate_manifest(recs)
        self.assertTrue(any("do not exist" in p for p in problems))


class TestMlaadTiny(unittest.TestCase):
    """MLAAD-tiny pairs original/<lang>/<stem>.wav with fake/<lang>/<gen>/<stem>.wav."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        root = Path(self.tmp)
        synth.make_wav(root / "original/en/poisoned_pen_12_f000382.wav")
        synth.make_wav(root / "fake/en/Edge-TTS/poisoned_pen_12_f000382.wav")
        synth.make_wav(root / "original/de/zweiplaneten_10_lasswitz_f000289.wav")
        synth.make_wav(root / "fake/de/CaroTTS/zweiplaneten_10_lasswitz_f000289.wav")
        self.records = manifests.scan_mlaad_tiny(root)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_labels_and_generators(self):
        by_label = {r.label: [] for r in self.records}
        for r in self.records:
            by_label[r.label].append(r)
        self.assertEqual(len(by_label[0]), 2)
        self.assertEqual(len(by_label[1]), 2)
        self.assertEqual({r.generator for r in by_label[1]}, {"Edge-TTS", "CaroTTS"})
        self.assertEqual({r.generator for r in by_label[0]}, {""})

    def test_fake_inherits_the_originals_book(self):
        spoof = {r.lang: r for r in self.records if r.label == 1}
        bona = {r.lang: r for r in self.records if r.label == 0}
        for lang in ("en", "de"):
            self.assertEqual(spoof[lang].speaker, bona[lang].speaker)

    def test_utterances_are_unique_across_a_pair(self):
        self.assertEqual(len({r.utt_id for r in self.records}), len(self.records))


class TestAsvspoof2019La(unittest.TestCase):
    """Labels and speakers come from the CM protocol, not from the filenames."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        root = Path(self.tmp) / "LA"
        for split, ids in (("train", ["LA_T_1"]), ("eval", ["LA_E_2", "LA_E_3"])):
            for fid in ids:
                synth.make_wav(root / f"ASVspoof2019_LA_{split}/flac/{fid}.wav")
        proto = root / "ASVspoof2019_LA_cm_protocols"
        proto.mkdir(parents=True)
        # The real corpus ends the training protocol .trn.txt and the dev and
        # eval protocols .trl.txt; the names here must match it or the scanner
        # passes a filename it will never be given.
        (proto / "ASVspoof2019.LA.cm.train.trn.txt").write_text(
            "LA_0010 LA_T_1 - - bonafide\n")
        (proto / "ASVspoof2019.LA.cm.eval.trl.txt").write_text(
            "LA_0020 LA_E_2 - - bonafide\n"
            "LA_0020 LA_E_3 - A07 spoof\n")
        self.records = manifests.scan_asvspoof2019_la(Path(self.tmp))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_every_protocol_row_with_audio_becomes_a_record(self):
        self.assertEqual(len(self.records), 3)

    def test_bonafide_and_spoof_labels(self):
        self.assertEqual(sum(r.label == 0 for r in self.records), 2)
        self.assertEqual(sum(r.label == 1 for r in self.records), 1)

    def test_speaker_comes_from_the_protocol(self):
        self.assertEqual({r.speaker for r in self.records},
                         {"asvspoof2019_la/LA_0010", "asvspoof2019_la/LA_0020"})

    def test_split_is_readable_back(self):
        splits = sorted(manifests.split_of(r) for r in self.records)
        self.assertEqual(splits, ["eval", "eval", "train"])

    def test_all_three_real_protocol_names_are_found(self):
        """train.trn.txt, dev.trl.txt and eval.trl.txt must all be scanned."""
        tmp = tempfile.mkdtemp()
        try:
            root = Path(tmp) / "LA"
            proto = root / "ASVspoof2019_LA_cm_protocols"
            proto.mkdir(parents=True)
            for split, suffix, fid in (("train", "trn", "LA_T_1"),
                                       ("dev", "trl", "LA_D_2"),
                                       ("eval", "trl", "LA_E_3")):
                synth.make_wav(
                    root / f"ASVspoof2019_LA_{split}/flac/{fid}.wav")
                (proto / f"ASVspoof2019.LA.cm.{split}.{suffix}.txt").write_text(
                    f"LA_0001 {fid} - - bonafide\n")
            got = sorted(manifests.split_of(r) for r in
                         manifests.scan_asvspoof2019_la(Path(tmp)))
            self.assertEqual(got, ["dev", "eval", "train"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
