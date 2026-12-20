"""End-to-end rehearsal on a synthetic corpus.

This is an instrument check, not an experiment: the audio is sine waves, so
every number it prints is meaningless as a result.  What it proves is that
manifests -> codecs -> training -> four-cell evaluation -> bootstrap -> gate
all connect, on CPU, with no corpus and no GPU.

Never copy numbers from results/dry_run.json into the paper.  The file is
stamped `"synthetic": true` for exactly that reason.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from . import config, manifests
from .evaluate import evaluate_four_cell
from .models import build_model
from .train import train_one


def _toy_corpus(root: Path, n_speakers: int = 6, per_speaker: int = 6,
                seconds: float = 0.6) -> Path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
    from synth import make_wav  # local import: tests are not a package

    for lang, base in (("en", 0), ("de", 3)):
        for k in range(3):
            for j in range(per_speaker):
                freq = 180 + 15 * (base + k) + 3 * j
                make_wav(root / f"corpus/{lang}/spk{k}/u{k}_{j}.wav",
                         seconds=seconds, freq=freq)
    return root / "corpus"


def run(seed: int = 0, epochs: int = 2, crop: int = 8_000) -> dict:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        corpus = _toy_corpus(root)
        records = []
        for lang in ("en", "de"):
            for i in range(3):
                for j in range(6):
                    p = corpus / lang / f"spk{i}" / f"u{i}_{j}.wav"
                    records.append(manifests.Record(
                        utt_id=f"{lang}_{i}_{j}", path=str(p),
                        label=j % 2, speaker=f"{lang}_spk{i}",
                        lang=lang, dataset=lang))
        # Explicit, not random: the dry run must always keep at least two
        # test speakers in each accent group, or the bootstrap cannot run.
        train = [r for r in records if r.speaker.endswith("spk0")]
        test = [r for r in records if not r.speaker.endswith("spk0")]
        matched = [r for r in test if r.lang == "en"]
        shifted = [r for r in test if r.lang == "de"]

        train_result = train_one("lcnn", train, train, root / "run", seed=seed,
                                 epochs=epochs, batch_size=4, lr=1e-3,
                                 num_workers=0, device="cpu",
                                 crop_samples=crop)

        model = build_model("lcnn")
        state = torch.load(root / "run" / "best.pt", map_location="cpu")
        model.load_state_dict(state)
        model.eval()

        result = evaluate_four_cell(model, matched, shifted,
                                    torch.device("cpu"), codec="g711_alaw",
                                    n_resamples=20, seed=seed)
        result["synthetic"] = True
        result["dry_run"] = True
        result["model"] = "lcnn"
        result["note"] = ("synthetic sine-wave corpus; numbers are an "
                          "instrument check and must not be reported as results")
        result["train"] = {"best_val_eer": train_result["best_val_eer"],
                           "epochs_run": train_result["epochs_run"]}
        return result


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "results" / "dry_run.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    data = run()
    out.write_text(json.dumps(data, indent=2))
    print(json.dumps({"gate": data["gate"], "out": str(out)}, indent=2))
