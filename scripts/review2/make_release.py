"""Assemble the release bundle described in Appendix C (review 2, item 8).

Copies, never moves: manifests, evaluation JSONs, run configs and metrics,
the review-2 scores and analyses, and the analysis scripts. Writes
``mlaad_tiny_audio.sha256`` for every MLAAD-tiny file a manifest names that
exists on this machine, and ``SHA256SUMS`` over the bundle itself.

No audio is copied. Run from thesis-v4/ when nothing heavy is running:

    python3 scripts/review2/make_release.py
"""
from __future__ import annotations

import csv
import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "release"
KEEP = ("manifest.csv", "config.json", "metrics.json")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


HOME = str(Path.home())


def copy(src: Path) -> None:
    """Copy one file; text files lose this machine's absolute paths, so the
    bundle names files relative to the repository and carries no home folder."""
    dst = OUT / src.relative_to(ROOT)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix in (".csv", ".json", ".txt", ".md", ".py", ".sh"):
        text = src.read_text(encoding="utf-8", errors="replace")
        text = text.replace(str(ROOT) + "/", "").replace(HOME, "~")
        dst.write_text(text, encoding="utf-8")
    else:
        shutil.copy2(src, dst)


LICENSE = """MIT License

Copyright (c) 2026 Kudomo-Abasi Akpan Ekpo

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

README = """# Language Shift and Channel Compression in Audio Deepfake Detection

Code, run manifests, configurations, metrics and per-utterance scores for the
M.Sc. thesis *Language Shift and Channel Compression in Audio Deepfake
Detection: A Four-Cell Interaction Study* (Near East University, 2026).
Appendix C of the thesis describes this release.

Archived on Zenodo: v1.0.1 is https://doi.org/10.5281/zenodo.25487839 (v1.0.0: https://doi.org/10.5281/zenodo.25465739); the
concept DOI https://doi.org/10.5281/zenodo.25465738 resolves to the latest version.

## Contents

- `py/` — the pipeline: corpus manifests, codec simulation, features, the four
  detectors (MelCNN, LCNN, RawNet2, AASIST), training, evaluation and metrics.
- `scripts/` — the run scripts, the recomputation scripts behind the review
  checks (`scripts/recompute/`) and the second-review analyses
  (`scripts/review2/`: pooled inference, calibration, DET curves, acoustic
  audit, gate composition, this release).
- `tests/` — the unit tests (`python3 -m unittest discover -s tests`).
- `results/` — per-run `manifest.csv`, `config.json`, `metrics.json`, the
  four-cell results, and `results/review2/` with the score dumps and analyses.
- `mlaad_tiny_audio.sha256` — SHA-256 of every MLAAD-tiny audio file a
  manifest names, so a re-download can be checked file by file.
- `SHA256SUMS` — checksums of every file here: `shasum -a 256 -c SHA256SUMS`.

No audio is included.

## Data

| Corpus | Where | Licence |
| --- | --- | --- |
| MLAAD | https://huggingface.co/datasets/mueller91/MLAAD (gated) | CC-BY-NC-4.0 |
| MLAAD-tiny | https://huggingface.co/datasets/mueller91/MLAAD-tiny, revision `9143e5ea709575ebab6bec52840a1043aada7bb1` | CC-BY-NC-4.0 |
| ASVspoof 2019 LA | https://datashare.ed.ac.uk/handle/10283/3336 | ODC-By |

The full MLAAD download (2026-10-22) did not pin a revision; see the thesis,
Appendix C.

## Licences

The code (`py/`, `scripts/`, `tests/`) is released under the MIT licence in
`LICENSE`. The manifests and score files under `results/` are derived from
CC-BY-NC-4.0 corpora and carry those terms: non-commercial use, with
attribution to the corpus authors.
"""


CITATION = """cff-version: 1.2.0
message: "If you use this code, please cite the thesis it accompanies."
title: "Language Shift and Channel Compression in Audio Deepfake Detection: code and release bundle"
type: software
license: MIT
authors:
  - family-names: "Akpan Ekpo"
    given-names: "Kudomo-Abasi"
    affiliation: "Near East University"
repository-code: "https://github.com/Kudomo-Abasi/language-shift-codec-deepfake"
version: "1.0.1"
date-released: "2026-12-21"
"""


def main() -> None:
    # Rebuild in place but keep the git repository the bundle is published from.
    OUT.mkdir(exist_ok=True)
    for child in OUT.iterdir():
        if child.name in (".git", ".gitignore"):
            continue
        shutil.rmtree(child) if child.is_dir() else child.unlink()
    n = 0
    for p in (ROOT / "results").rglob("*"):
        if not p.is_file():
            continue
        if p.name in KEEP or p.name.startswith("fourcell_") or "review2" in p.parts \
                or "instrument_official" in p.parts \
                or p.name.startswith("accent_survival"):
            copy(p)
            n += 1
    for d in ("py", "scripts", "tests"):
        for p in sorted((ROOT / d).rglob("*.py")) + sorted((ROOT / d).rglob("*.sh")):
            if "__pycache__" not in p.parts:
                copy(p)
                n += 1
    print(f"{n} files copied")

    # checksums of the retained MLAAD-tiny audio that any manifest names
    named = set()
    for m in (ROOT / "results").rglob("manifest.csv"):
        with m.open(newline="") as f:
            for row in csv.DictReader(f):
                for key in ("path", "file", "audio", "wav"):
                    if row.get(key):
                        named.add(row[key])
                        break
    lines, missing = [], 0
    for rel in sorted(named):
        p = Path(rel)
        p = p if p.is_absolute() else ROOT / p
        if "mlaad_tiny" not in str(p):
            continue
        if not p.exists():
            missing += 1
            continue
        lines.append(f"{sha256(p)}  {p.relative_to(ROOT)}")
    (OUT / "mlaad_tiny_audio.sha256").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} MLAAD-tiny audio checksums, {missing} named files not on disk")

    (OUT / "README.md").write_text(README, encoding="utf-8")
    (OUT / "LICENSE").write_text(LICENSE, encoding="utf-8")
    (OUT / "CITATION.cff").write_text(CITATION, encoding="utf-8")
    sums = [f"{sha256(p)}  {p.relative_to(OUT)}"
            for p in sorted(OUT.rglob("*"))
            if p.is_file() and p.name != "SHA256SUMS" and ".git" not in p.relative_to(OUT).parts]
    (OUT / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(f"SHA256SUMS over {len(sums)} files -> {OUT}")


if __name__ == "__main__":
    main()
