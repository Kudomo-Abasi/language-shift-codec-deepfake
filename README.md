# Language Shift and Channel Compression in Audio Deepfake Detection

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
