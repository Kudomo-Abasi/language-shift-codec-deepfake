"""Dataset scanners and the canonical manifest schema.

A manifest row is the unit every later stage works on:

    utt_id   stable identifier (dataset/speaker/stem)
    path     absolute path to the audio file
    label    0 = bona fide, 1 = spoof
    speaker  speaker or synthesised-voice identifier
    lang     language tag where the corpus provides one
    accent   accent tag where the corpus provides one
    dataset  corpus name
    generator  TTS/vocoder name where known

Scanners never raise on a missing corpus: they return an empty list and the
caller decides.  This keeps the dry run reproducible on a machine that has no
data, which is exactly the situation the local 8 GB Mac is in.
"""
from __future__ import annotations

import csv
import hashlib
import random
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".amr", ".gsm"}


@dataclass
class Record:
    utt_id: str
    path: str
    label: int
    speaker: str
    lang: str = ""
    accent: str = ""
    dataset: str = ""
    generator: str = ""

    def to_row(self) -> dict:
        return asdict(self)


def _audio_files(root: Path) -> Iterable[Path]:
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXT)


def _rel_parts(path: Path, root: Path) -> List[str]:
    try:
        return list(path.relative_to(root).parts)
    except ValueError:
        return list(path.parts)


def _utt_id(dataset: str, stem: str, path: Path) -> str:
    digest = hashlib.sha1(str(path).encode()).hexdigest()[:8]
    return f"{dataset}/{stem}/{digest}"


# ---------------------------------------------------------------------------
# Scanners
# ---------------------------------------------------------------------------
def scan_mlaad(root: Path) -> List[Record]:
    """MLAAD: ``<root>/<language>/<generator>/<file>`` — every file is synthetic.

    The Hub repo nests one level deeper than the flat ``<language>/<file>``
    layout this scanner was first written for (``fake/de/ElevenLabs-v3/x.wav``),
    so the generator is read when it is there and left empty when it is not.
    Point ``root`` at the downloaded ``fake`` directory.

    The speaker proxy is the audiobook a segment came from, recovered from the
    file stem -- *not* the generator.  Every full-MLAAD fake keeps the
    ``<book>_<chapter>_f<segment>`` naming of the original it was synthesised
    from (60 of 61 sampled ``fake/en/ChatTTS`` books are also shipped as
    originals in MLAAD-tiny), so the same book can be paired across the label
    and a speaker-disjoint split stays honest.  Using the parent directory
    grouped every utterance of one generator under one "speaker", which put the
    same book on both sides of the split.
    """
    root = Path(root)
    out: List[Record] = []
    for p in _audio_files(root):
        parts = _rel_parts(p, root)
        lang = parts[0] if len(parts) > 1 else "unknown"
        generator = parts[1] if len(parts) > 2 else ""
        out.append(Record(
            utt_id=_utt_id("mlaad", p.stem, p), path=str(p), label=1,
            speaker=f"book/{lang}/{_book_stem(p.stem)}", lang=lang,
            generator=generator, dataset="mlaad",
        ))
    return out


def _book_stem(stem: str) -> str:
    """Recover the audiobook a MLAAD segment came from.

    MLAAD-tiny ships ``<book>_<chapter>_f<segment>`` (and sometimes an author
    suffix, e.g. ``zweiplaneten_10_lasswitz_f000289``).  One LibriVox audiobook
    is read by one narrator, so the book is the closest speaker proxy the
    filenames expose; fakes inherit the book of the original they were made
    from, which keeps speaker identity from being confounded with the label.
    """
    s = re.sub(r"_f\d+$", "", stem)
    s = re.sub(r"_\d+$", "", s)
    return s


def scan_mlaad_tiny(root: Path, kinds: Sequence[str] = ("original", "fake")) -> List[Record]:
    """MLAAD-tiny: ``original/<lang>/<stem>.wav`` and ``fake/<lang>/<gen>/<stem>.wav``.

    Every fake is paired by stem with the original it was synthesised from, so
    a fake and its original share a speaker proxy and a text.

    ``kinds`` narrows the scan to one side of that pair.  The full-scale run
    takes ``kinds=("original",)``: MLAAD-tiny is then only the *real* class,
    and the fakes come from :func:`scan_mlaad` over the full repo, which keeps
    the pair intact while lifting the utterance count.  The speaker string is
    the shared ``book/<lang>/<book>`` prefix for the same reason -- it has to
    match :func:`scan_mlaad` or the two corpora would look like disjoint sets
    of speakers and silence the very pairing the design relies on.
    """
    root = Path(root)
    out: List[Record] = []
    for p in _audio_files(root):
        parts = _rel_parts(p, root)
        if len(parts) < 3:
            continue
        kind, lang = parts[0], parts[1]
        if kind not in kinds or kind not in ("original", "fake"):
            continue
        label = 0 if kind == "original" else 1
        generator = parts[2] if kind == "fake" and len(parts) > 3 else ""
        book = _book_stem(p.stem)
        tag = generator or "orig"
        out.append(Record(
            utt_id=f"mlaad_tiny/{lang}/{tag}/{p.stem}",
            path=str(p), label=label,
            speaker=f"book/{lang}/{book}",
            lang=lang, dataset="mlaad_tiny", generator=generator,
        ))
    return out


def scan_mailabs(root: Path) -> List[Record]:
    """M-AILABS: <root>/<language>/<speaker>/<file> — bona fide."""
    root = Path(root)
    out: List[Record] = []
    for p in _audio_files(root):
        parts = _rel_parts(p, root)
        lang = parts[0] if len(parts) > 1 else "unknown"
        speaker = parts[1] if len(parts) > 2 else p.parent.name
        out.append(Record(
            utt_id=_utt_id("mailabs", p.stem, p), path=str(p), label=0,
            speaker=f"mailabs/{speaker}", lang=lang, dataset="mailabs",
        ))
    return out


def _parse_vctk_speakers(root: Path) -> Dict[str, str]:
    """speaker-info.txt: ID AGE GENDER ACCENTS REGION COMMENT"""
    info = root / "speaker-info.txt"
    accents: Dict[str, str] = {}
    if not info.exists():
        return accents
    for line in info.read_text(errors="ignore").splitlines():
        line = line.strip()
        if not line or line.lower().startswith("id"):
            continue
        fields = line.split()
        if len(fields) >= 4:
            accents[fields[0]] = fields[3]
    return accents


def scan_vctk(root: Path) -> List[Record]:
    """VCTK: wav48/pXXX/pXXX_YYY.wav, accent from speaker-info.txt."""
    root = Path(root)
    accents = _parse_vctk_speakers(root)
    out: List[Record] = []
    for p in _audio_files(root):
        speaker = p.stem.split("_")[0]
        out.append(Record(
            utt_id=_utt_id("vctk", p.stem, p), path=str(p), label=0,
            speaker=f"vctk/{speaker}", lang="en",
            accent=accents.get(speaker, "unknown"), dataset="vctk",
        ))
    return out


def scan_l2arctic(root: Path) -> List[Record]:
    """L2-ARCTIC: <root>/<speaker>/<file>; speaker ID carries the L1 group."""
    root = Path(root)
    out: List[Record] = []
    for p in _audio_files(root):
        speaker = p.parent.name
        # Speaker IDs encode the L1 background (e.g. ABA, BWC, ...); keep the
        # directory name and let the caller map it to a language if needed.
        out.append(Record(
            utt_id=_utt_id("l2arctic", p.stem, p), path=str(p), label=0,
            speaker=f"l2arctic/{speaker}", lang="en", accent=speaker,
            dataset="l2arctic",
        ))
    return out


def scan_crema_d(root: Path) -> List[Record]:
    """CREMA-D: <id>_<sentence>_<emotion>_<intensity>.wav."""
    root = Path(root)
    out: List[Record] = []
    for p in _audio_files(root):
        speaker = p.stem.split("_")[0]
        out.append(Record(
            utt_id=_utt_id("cremad", p.stem, p), path=str(p), label=0,
            speaker=f"cremad/{speaker}", lang="en", dataset="cremad",
        ))
    return out


def _read_protocol_labels(path: Path) -> Dict[str, int]:
    """ASVspoof protocol: first column is the utterance id, last is bonafide/spoof."""
    labels: Dict[str, int] = {}
    if not path.exists():
        return labels
    for line in path.read_text(errors="ignore").splitlines():
        fields = line.split()
        if len(fields) < 2:
            continue
        labels[fields[0]] = 0 if fields[-1].lower().startswith("bonafide") else 1
    return labels


def scan_asvspoof5(root: Path) -> List[Record]:
    """ASVspoof5: locate the protocol file under the corpus root."""
    root = Path(root)
    labels: Dict[str, int] = {}
    for candidate in ("keys", "protocols", "ASVspoof5"):
        for f in (root / candidate).rglob("*.txt") if (root / candidate).exists() else []:
            labels.update(_read_protocol_labels(f))
    out: List[Record] = []
    for p in _audio_files(root):
        if p.stem not in labels:
            continue
        out.append(Record(
            utt_id=_utt_id("asvspoof5", p.stem, p), path=str(p),
            label=labels[p.stem], speaker=f"asvspoof5/{p.parent.name}",
            lang="en", dataset="asvspoof5",
        ))
    return out


ASVSPOOF2019_SPLITS = ("train", "dev", "eval")


def _asvspoof2019_protocols(root: Path) -> Dict[str, Path]:
    """Map split -> CM protocol file, for either ``LA/`` or its parent.

    The corpus does not use one suffix for all three splits: the training
    protocol ends ``.trn.txt`` and the dev and eval protocols end ``.trl.txt``
    (``ASVspoof2019.LA.cm.{train.trn,dev.trl,eval.trl}.txt``).  Matching on
    ``.trn.txt`` therefore finds only the training split, whose 25,380 rows
    then look like the whole corpus.
    """
    out: Dict[str, Path] = {}
    for proto in sorted(Path(root).rglob("ASVspoof2019.LA.cm.*.txt")):
        for split in ASVSPOOF2019_SPLITS:
            if f".cm.{split}." in proto.name:
                out[split] = proto
    return out


def scan_asvspoof2019_la(root: Path) -> List[Record]:
    """ASVspoof 2019 logical access, read through its CM protocol files.

    The corpus is VCTK-sourced and entirely English, so it carries no accent
    axis: it is here only for the published-baseline instrument check (AASIST
    reports 0.83 % EER on the eval partition).  The split is encoded in
    ``utt_id`` as ``asvspoof2019_la/<split>/<file_id>`` because ``Record`` has
    no split field; :func:`split_of` reads it back.
    """
    root = Path(root)
    protos = _asvspoof2019_protocols(root)
    if not protos:
        return []
    audio = {p.stem: p for p in _audio_files(root)}
    out: List[Record] = []
    for split, proto in protos.items():
        for line in proto.read_text().splitlines():
            fields = line.split()
            if len(fields) < 5:
                continue
            speaker, file_id, system, key = fields[0], fields[1], fields[3], fields[4]
            path = audio.get(file_id)
            if path is None:
                continue
            spoof = not key.lower().startswith("bonafide")
            out.append(Record(
                utt_id=f"asvspoof2019_la/{split}/{file_id}",
                path=str(path), label=1 if spoof else 0,
                speaker=f"asvspoof2019_la/{speaker}", lang="en",
                dataset="asvspoof2019_la",
                generator=system if spoof and system != "-" else "",
            ))
    return out


def split_of(rec: Record) -> str:
    """The split a record was scanned from, e.g. ``"eval"``."""
    parts = rec.utt_id.split("/")
    return parts[1] if len(parts) > 2 else ""


def scan_wavefake(root: Path) -> List[Record]:
    """WaveFake: <generator>/*.wav — synthetic."""
    root = Path(root)
    out: List[Record] = []
    for p in _audio_files(root):
        generator = p.parent.name
        out.append(Record(
            utt_id=_utt_id("wavefake", p.stem, p), path=str(p), label=1,
            speaker=f"wavefake/{generator}", lang="en",
            dataset="wavefake", generator=generator,
        ))
    return out


def scan_in_the_wild(root: Path) -> List[Record]:
    """In-the-Wild: meta.csv with a label column."""
    root = Path(root)
    meta = root / "meta.csv"
    labels: Dict[str, int] = {}
    if meta.exists():
        with meta.open() as fh:
            for row in csv.DictReader(fh):
                stem = Path(row.get("file", "")).stem
                lab = str(row.get("label", "spoof")).lower()
                if stem:
                    labels[stem] = 0 if lab.startswith("bonafide") or lab == "real" else 1
    out: List[Record] = []
    for p in _audio_files(root):
        lab = labels.get(p.stem)
        if lab is None:
            continue
        out.append(Record(
            utt_id=_utt_id("itw", p.stem, p), path=str(p), label=lab,
            speaker=f"itw/{p.parent.name}", lang="en", dataset="itw",
        ))
    return out


SCANNERS = {
    "mlaad": scan_mlaad,
    "mlaad_tiny": scan_mlaad_tiny,
    "mailabs": scan_mailabs,
    "vctk": scan_vctk,
    "l2arctic": scan_l2arctic,
    "cremad": scan_crema_d,
    "asvspoof5": scan_asvspoof5,
    "asvspoof2019_la": scan_asvspoof2019_la,
    "wavefake": scan_wavefake,
    "itw": scan_in_the_wild,
}


def build_manifest(dataset: str, root: Path) -> List[Record]:
    if dataset not in SCANNERS:
        raise ValueError(f"unknown dataset {dataset!r}; known: {sorted(SCANNERS)}")
    return SCANNERS[dataset](Path(root))


def write_manifest(records: Sequence[Record], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(Record.__dataclass_fields__)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in records:
            w.writerow(r.to_row())


def read_manifest(path: Path) -> List[Record]:
    with Path(path).open() as fh:
        return [Record(**{k: row[k] for k in Record.__dataclass_fields__ if k in row})
                for row in csv.DictReader(fh)]


# ---------------------------------------------------------------------------
# Accent operationalisations
# ---------------------------------------------------------------------------
def accent_group(rec: Record, mode: str = "language") -> str:
    """Return the accent/language group a record belongs to.

    mode="language"        -> the corpus language tag (cross-lingual shift)
    mode="english_accent"  -> the accent metadata available for that corpus
    """
    if mode == "language":
        return rec.lang or "unknown"
    if mode == "english_accent":
        if rec.dataset == "vctk" and rec.accent:
            return rec.accent
        if rec.dataset == "l2arctic" and rec.accent:
            return rec.accent
        return rec.lang or "unknown"
    raise ValueError(f"unknown accent mode {mode!r}")


def split_by_speaker(records: Sequence[Record], test_fraction: float = 0.2,
                     seed: int = 0,
                     stratify: Optional[Callable[[Record], str]] = None
                     ) -> Tuple[List[Record], List[Record]]:
    """Speaker-disjoint train/test split.

    Splitting by utterance leaks speaker identity across the boundary and
    inflates every metric, so the split unit is the speaker.

    ``stratify`` optionally maps a record to a group name; each group then
    contributes its own speaker-disjoint hold-out, so no group can vanish from
    the test side.  Without it the split is a single pool, and a small group can
    end up entirely in train — which is what the accent axis (V4-112) would hit
    at 20 % over 66 speakers.  The default is unchanged.
    """
    speakers = sorted({r.speaker for r in records})
    rng = random.Random(seed)

    if stratify is None:
        rng.shuffle(speakers)
        n_test = max(1, int(round(len(speakers) * test_fraction)))
        test_set = set(speakers[:n_test])
    else:
        # A speaker's group is the majority group of its records; a speaker
        # whose records disagree would otherwise be counted in both.
        groups: Dict[str, Dict[str, int]] = {}
        for r in records:
            g = str(stratify(r))
            groups.setdefault(r.speaker, {})
            groups[r.speaker][g] = groups[r.speaker].get(g, 0) + 1
        by_group: Dict[str, List[str]] = {}
        for spk, counts in groups.items():
            g = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
            by_group.setdefault(g, []).append(spk)
        test_set = set()
        for g in sorted(by_group):
            spks = sorted(by_group[g])
            rng.shuffle(spks)
            n_test = max(1, int(round(len(spks) * test_fraction)))
            test_set.update(spks[:n_test])

    train = [r for r in records if r.speaker not in test_set]
    test = [r for r in records if r.speaker in test_set]
    return train, test


def four_cell_assignment(records: Sequence[Record], matched_groups: Sequence[str],
                         accent_mode: str = "language") -> Dict[str, List[Record]]:
    """Assign every test record to a cell *before* any codec is applied.

    A = matched accent, clean      B = matched accent, codec
    C = shifted accent, clean      D = shifted accent, codec

    The codec twin of each record is produced by py.codecs; this function only
    partitions the clean records so that A/B and C/D are guaranteed to contain
    exactly the same utterances.
    """
    matched = set(matched_groups)
    cells: Dict[str, List[Record]] = {c: [] for c in ("A", "B", "C", "D")}
    for r in records:
        group = accent_group(r, accent_mode)
        if group in matched:
            cells["A"].append(r)
            cells["B"].append(r)
        else:
            cells["C"].append(r)
            cells["D"].append(r)
    return cells


def manifest_summary(records: Sequence[Record]) -> dict:
    """Counts used by the validation step and by the paper's data table."""
    summary = {
        "total": len(records),
        "bona_fide": sum(1 for r in records if r.label == 0),
        "spoof": sum(1 for r in records if r.label == 1),
        "datasets": {},
        "languages": {},
        "accents": {},
        "speakers": len({r.speaker for r in records}),
    }
    for r in records:
        summary["datasets"][r.dataset] = summary["datasets"].get(r.dataset, 0) + 1
        if r.lang:
            summary["languages"][r.lang] = summary["languages"].get(r.lang, 0) + 1
        if r.accent:
            summary["accents"][r.accent] = summary["accents"].get(r.accent, 0) + 1
    return summary


def validate_manifest(records: Sequence[Record], require_speakers: bool = True) -> List[str]:
    """Return a list of human-readable problems; empty means the manifest is usable."""
    problems: List[str] = []
    if not records:
        return ["manifest is empty"]
    labels = {r.label for r in records}
    if labels != {0, 1}:
        problems.append(f"manifest needs both classes, found labels={sorted(labels)}")
    missing = [r.path for r in records if not Path(r.path).exists()]
    if missing:
        problems.append(f"{len(missing)} files do not exist (first: {missing[0]})")
    if require_speakers and len({r.speaker for r in records}) < 2:
        problems.append("fewer than two speakers; a speaker-disjoint split is impossible")
    return problems
