"""Published-baseline instrument check on ASVspoof 2019 LA.

Pre-registration, analysis-plan step 1: before any condition of the main study
is interpreted, the pipeline must reproduce a *published* EER on a corpus where
one exists.  If it cannot, the fault is in the instrument and every later
number is suspect.

The pilot on MLAAD-tiny could not run this check (MLADD publishes no EER for
our exact protocol and ASVspoof 5 is a 142 GB download), so it was skipped and
logged as a deviation.  This module reinstates it on ASVspoof 2019 LA, the
corpus the reference numbers are quoted on.

The reference is AASIST (Jung et al., ICASSP 2022), which reports **0.83 %
EER** and **0.0079 min t-DCF** on the LA eval partition.  The tolerance is the
one fixed in advance: 3 EER points.

What this check can and cannot say
----------------------------------
It asks whether *our* AASIST implementation learns a spoofing task at all.  It
does not reproduce the paper's exact recipe (no scheduler sweeps, a capped
epoch budget), so a small excess over 0.83 % is expected; an EER in the tens
of percent means the implementation is broken, which is the hypothesis the
check exists to test.

The published number is produced *with* RawBoost augmentation, and the LA
eval partition contains attack families absent from train and dev.  Without
the augmentation the first run of this check (2026-10-19) reached 0.28 % dev
EER and 18.46 % eval EER: the implementation learns, but only the training
attacks.  ``--augment`` applies :func:`py.data_audio.rawboost`, which is what
makes the comparison to 0.83 % meaningful; both runs are kept.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Sequence

from . import config, evaluate, manifests, train
from .manifests import Record

# Jung et al. 2022, Table II (ASVspoof 2019 LA eval, with RawBoost).
PUBLISHED = {"aasist": {"eer": 0.83, "min_tdcf": 0.0079}}
# The published network itself (models/aasist_official.py) is held to the same reference.
PUBLISHED["aasist_official"] = PUBLISHED["aasist"]
TOLERANCE_EER = 3.0


def split_records(records: Sequence[Record]) -> Dict[str, List[Record]]:
    out: Dict[str, List[Record]] = {"train": [], "dev": [], "eval": []}
    for r in records:
        split = manifests.split_of(r)
        if split in out:
            out[split].append(r)
    return out


def cap(records: Sequence[Record], n: int, seed: int = 0) -> List[Record]:
    if not n or n >= len(records):
        return list(records)
    step = len(records) / float(n)
    return [records[int(i * step)] for i in range(n)]


def verdict_for(measured_eer: float, reference_eer: float,
                tolerance: float = TOLERANCE_EER) -> dict:
    """The pre-registered decision: within tolerance, the instrument passes."""
    delta = measured_eer - reference_eer
    passed = abs(delta) <= tolerance
    return {
        "verdict": "PASS" if passed else "FAIL",
        "measured_eer": measured_eer,
        "published_eer": reference_eer,
        "delta": delta,
        "tolerance": tolerance,
        "reason": (
            f"within {tolerance} EER points of the published baseline"
            if passed else
            f"{abs(delta):.2f} EER points from the published baseline "
            f"(tolerance {tolerance}): the instrument is not reproducing a "
            f"known result and the study must stop"
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.DATA_DIR / "asvspoof2019"))
    ap.add_argument("--model", default="aasist")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--train-cap", type=int, default=0,
                    help="0 uses the whole training partition")
    ap.add_argument("--dev-cap", type=int, default=0)
    ap.add_argument("--eval-cap", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-batch-size", type=int, default=0,
                    help="0 reuses --batch-size; forward-only passes can be larger "
                         "than training batches without the gradient memory")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--augment", action="store_true",
                    help="apply RawBoost-style augmentation during training")
    ap.add_argument("--feature", default="wave", choices=("wave", "wave_raw", "mel"),
                    help="input feature; melcnn uses cached log-mel")
    ap.add_argument("--recipe", default="pipeline", choices=("pipeline", "official"),
                    help="official: the published AASIST optimiser, schedule and loss "
                         "(use with --feature wave_raw, --lr 1e-4, --batch-size 24)")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default=str(config.RESULTS_DIR / "instrument"))
    args = ap.parse_args()

    t0 = time.time()
    records = manifests.scan_asvspoof2019_la(Path(args.data))
    if not records:
        raise SystemExit(
            f"no ASVspoof 2019 LA protocol found under {args.data}; expected "
            f"ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.*.trn.txt")
    splits = split_records(records)
    for name, rs in splits.items():
        print(f"  {name}: {len(rs)} utterances, "
              f"{len({r.speaker for r in rs})} speakers", flush=True)

    fit = cap(splits["train"], args.train_cap)
    dev = cap(splits["dev"], args.dev_cap)
    ev = cap(splits["eval"], args.eval_cap)
    if not fit or not ev:
        raise SystemExit("train or eval partition is empty")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Validation for early stopping is the *dev* partition, which the protocol
    # keeps separate from eval: no eval utterance touches model selection.
    print(f"training {args.model} on {len(fit)} utterances "
          f"(<= {args.epochs} epochs, device={args.device})", flush=True)
    train_result = train.train_one(
        args.model, fit, dev, out_dir / f"train_{args.model}",
        seed=0, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        patience=args.patience, num_workers=args.workers,
        feature=args.feature, augment=args.augment,
        recipe=args.recipe, device=args.device, arm="instrument",
    )
    print("best dev EER:", train_result["best_val_eer"], flush=True)

    from . import metrics
    model, device = train.load_checkpoint(
        args.model, Path(train_result["checkpoint"]), device=args.device)
    scores = evaluate.score_records(model, ev, device, feature=args.feature,
                                    batch_size=args.eval_batch_size or args.batch_size)
    s = [v["score"] for v in scores.values()]
    y = [v["label"] for v in scores.values()]
    measured = {"eer": metrics.eer(s, y), "auc": metrics.auc(s, y),
                "min_tdcf": metrics.min_tdcf(s, y), "n": len(ev),
                "n_spoof": int(sum(y)), "n_bona": int(len(y) - sum(y))}

    ref = PUBLISHED.get(args.model)
    result = {
        "synthetic": False,
        "corpus": "asvspoof2019_la",
        "model": args.model,
        "measured": measured,
        "published": ref,
        "check": verdict_for(measured["eer"], ref["eer"]) if ref else {
            "verdict": "NO-REFERENCE",
            "reason": f"no published {args.model} EER is registered for "
                      f"ASVspoof 2019 LA in this module",
        },
        "train": {k: v for k, v in train_result.items() if k != "history"},
        "config": {
            "epochs_max": args.epochs, "patience": args.patience,
            "lr": args.lr, "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size or args.batch_size,
            "train_cap": args.train_cap, "dev_cap": args.dev_cap,
            "eval_cap": args.eval_cap, "device": args.device,
            "augment": args.augment, "feature": args.feature,
            "trainable_layers": getattr(model, "layers", None),
        },
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    # The augmented and unaugmented runs are both evidence: keep them apart
    # instead of letting the second overwrite the first.
    tag = "_aug" if args.augment else ""
    path = out_dir / f"instrument_{args.model}_asvspoof2019_la{tag}.json"
    evaluate.write_result(result, path)
    print(f"EER {measured['eer']:.2f}%  AUC {measured['auc']:.4f}  "
          f"min t-DCF {measured['min_tdcf']:.4f}", flush=True)
    if ref:
        c = result["check"]
        print(f"published {ref['eer']}% -> {c['verdict']} ({c['reason']})",
              flush=True)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
