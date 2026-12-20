"""Real pilot run on MLAAD-tiny.

This is the first run that produces numbers from real audio rather than the
synthetic dry run.  It is a *reduced* instantiation of the pre-registered
design and the differences are written down in docs/pre-registration.md
(deviations log):

  * corpus ......... MLAAD-tiny (the official small subset) instead of the
                     full MLAAD + ASVspoof 5 pool
  * accent axis .... language (en vs de) -- the pre-registered
                     `accent_mode="language"` operationalisation, not the
                     English-accent one
  * speakers ....... the audiobook a segment came from, which is the closest
                     speaker proxy MLAAD-tiny's filenames expose

Everything else is unchanged: speaker-disjoint split, identical utterances
inside each accent group, the four cells, the speaker-cluster bootstrap, and
the gate fixed on 2026-10-18 before any run.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import torch

from . import config, evaluate, manifests, train
from .manifests import Record


def _rng(seed: int) -> random.Random:
    return random.Random(seed)


def cap_balanced(records: Sequence[Record], per_class: int,
                 seed: int = 0) -> List[Record]:
    """Deterministically take at most ``per_class`` records of each label.

    Capping happens *after* the speaker split, so it can only shrink the
    evaluation set, never move a speaker across the boundary.
    """
    rng = _rng(seed)
    by_label: Dict[int, List[Record]] = defaultdict(list)
    for r in records:
        by_label[r.label].append(r)
    out: List[Record] = []
    for label in sorted(by_label):
        pool = sorted(by_label[label], key=lambda r: r.utt_id)
        rng.shuffle(pool)
        out.extend(pool[:per_class])
    return out


def size_matched_fit(fit_pool: Sequence[Record], de_train: Sequence[Record],
                     per_class: int, seed: int = 0):
    """The English-only control arm at the accent arm's training size (V4-152).

    ``fit_pool`` is the English fit set *before* capping; ``de_train`` is the
    German training pool the accent arm adds.  The target is the size the
    accent arm reaches after ``cap_balanced``; the plain arm's capped size is
    reached by the same call, so the top-up is exactly the German
    contribution's size.

    The English bona-fide pool is already exhausted by the plain cap — the
    accent arm's entire extra contribution is German *bona fide* audio — so
    the top-up has to come from English spoof.  That changes the class ratio
    and this function reports the size it actually reached so the caller can
    print it; it does not pretend the match is per-label.

    Raises ``RuntimeError`` when the English fit pool cannot reach the target:
    a short match must fail loudly, not silently return a smaller control.
    """
    plain = cap_balanced(fit_pool, per_class, seed=seed)
    target = len(cap_balanced(list(fit_pool) + list(de_train), per_class,
                              seed=seed))
    need = target - len(plain)
    used = {r.utt_id for r in plain}
    spare = sorted((r for r in fit_pool
                    if r.utt_id not in used and r.label == 1),
                   key=lambda r: r.utt_id)
    rng = _rng(seed + 104729)
    rng.shuffle(spare)
    if len(spare) < need:
        raise RuntimeError(
            f"size_match cannot reach the accent arm's {target} utterances: "
            f"the English fit pool has {len(spare)} unused spoof items and the "
            f"top-up needs {need}")
    matched = list(plain) + spare[:need]
    labels = Counter(r.label for r in matched)
    return matched, {
        "target_n": target,
        "plain_n": len(plain),
        "topped_up": need,
        "n_bona": labels.get(0, 0),
        "n_spoof": labels.get(1, 0),
    }


def build_splits(records: Sequence[Record], seed: int = 0,
                 test_fraction: float = 0.2, arm: str = "clean",
                 de_train_fraction: float = 0.8):
    """en train / en held-out (matched) / de (shifted), split by book.

    The secondary gate is a two-arm comparison, and it is only a comparison if
    both arms score the same held-out German books:

    ``arm="accent"``  split the shifted group by German book, add the training
                      part to the fit set, evaluate on the held-out part.
    ``arm="gate_plain"``  the *same* German partition and the *same* held-out
                      evaluation cell, but without addin the German training
                      books.  This is the control arm.
    ``arm="size_match"``  the *English-only* control at the accent arm's total
                      training size (V4-152).  The plain arm is smaller than
                      the accent arm by exactly the German bona-fide items, so
                      it cannot separate "trained on the shifted accent" from
                      "trained on more data".  This arm keeps the English fit
                      set and tops it up, from the same fit books, to the
                      accent arm's size; ``size_matched_fit`` does the top-up.
    ``arm="clean"``   every German book stays in the shifted cell: the main
                      four-cell design, a different experiment from the gate.
    """
    en = [r for r in records if r.lang == "en"]
    de = [r for r in records if r.lang == "de"]

    books = sorted({r.speaker for r in en})
    rng = _rng(seed)
    rng.shuffle(books)
    n_test = max(1, int(round(len(books) * test_fraction)))
    test_books = set(books[:n_test])

    en_train = [r for r in en if r.speaker not in test_books]
    en_test = [r for r in en if r.speaker in test_books]

    # Validation books are carved out of the training books, never from the
    # held-out ones, so model selection cannot see a test speaker.
    train_books = sorted({r.speaker for r in en_train})
    rng.shuffle(train_books)
    n_val = max(1, int(round(len(train_books) * 0.2)))
    val_books = set(train_books[:n_val])
    fit = [r for r in en_train if r.speaker not in val_books]
    val = [r for r in en_train if r.speaker in val_books]

    out = {
        "fit": fit, "val": val, "matched": en_test, "shifted": de,
        "test_books": len(test_books), "train_books": len(train_books),
        "val_books": len(val_books),
    }
    if arm in ("accent", "gate_plain", "size_match"):
        if not de:
            raise ValueError("the accent arm needs shifted-accent audio")
        # A separate stream so the en split above is bit-identical between the
        # two arms: the comparison must differ in the training data only.
        de_rng = _rng(seed + 7919)
        de_books = sorted({r.speaker for r in de})
        de_rng.shuffle(de_books)
        n_de_train = int(round(len(de_books) * de_train_fraction))
        de_train_books = set(de_books[:n_de_train])
        de_train = [r for r in de if r.speaker in de_train_books]
        de_test = [r for r in de if r.speaker not in de_train_books]
        out.update({
            # gate_plain keeps the same partition but trains exactly as the
            # main design does; that is the only difference between the arms.
            "fit": fit + de_train if arm == "accent" else fit,
            "shifted": de_test,
            # size_match trains on English only, but it needs the German
            # training pool to know what size to match.
            "de_train": de_train,
            "de_train_books": len(de_train_books),
            "de_test_books": len(de_books) - len(de_train_books),
        })
    elif arm != "clean":
        raise ValueError(f"unknown arm {arm!r}")
    out["arm"] = arm
    return out


def describe(name: str, records: Sequence[Record]) -> dict:
    labels = Counter(r.label for r in records)
    return {
        "name": name, "n": len(records),
        "n_bona": labels.get(0, 0), "n_spoof": labels.get(1, 0),
        "n_speakers": len({r.speaker for r in records}),
        "n_generators": len({r.generator for r in records if r.generator}),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.DATA_DIR / "mlaad_tiny"),
                    help="MLAAD-tiny root (original/ + fake/). With --fake-data, "
                         "only its original/ side is used, as the real class.")
    ap.add_argument("--fake-data", default=None,
                    help="full MLAAD 'fake/' root. When given, the fakes come "
                         "from here and --data supplies only the real class, so "
                         "the pair (real original, its fakes) is preserved while "
                         "the utterance count scales up.")
    ap.add_argument("--model", default="aasist")
    ap.add_argument("--codec", default="g711_alaw")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arm", default="clean",
                    choices=("clean", "accent", "gate_plain", "size_match"),
                    help="clean = the main four-cell design (all shifted books "
                         "held out); accent / gate_plain = the pre-registered "
                         "secondary gate, both scored on the same held-out 20%% "
                         "of shifted books, differing only in whether the "
                         "remaining 80%% join the training set; size_match = "
                         "the English-only control at the accent arm's total "
                         "training size (V4-152).")
    ap.add_argument("--de-train-fraction", type=float, default=0.8)
    ap.add_argument("--corpus-tag", default="",
                    help="suffix for the corpus label in the result JSON. Used "
                         "so the secondary-gate runs (which score a different "
                         "shifted cell) are never averaged with the main run.")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--train-cap", type=int, default=3000)
    ap.add_argument("--eval-cap", type=int, default=600)
    ap.add_argument("--lr", type=float, default=config.LR)
    ap.add_argument("--patience", type=int, default=config.EARLY_STOP_PATIENCE)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--feature", default=None,
                    help="wave | mel; defaults to mel for the melcnn model")
    ap.add_argument("--recipe", default="pipeline", choices=("pipeline", "official"),
                    help="official: the published AASIST optimiser, schedule and loss "
                         "(use with --feature wave_raw, --lr 1e-4, --batch-size 24)")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--checkpoint", default=None,
                    help="evaluate this checkpoint instead of training. The "
                         "splits are rebuilt from --seed, so pass the seed the "
                         "checkpoint was trained with.")
    ap.add_argument("--out", default=str(config.RESULTS_DIR / "pilot"))
    args = ap.parse_args()

    t0 = time.time()
    if args.fake_data:
        # Full-scale: real class from MLAAD-tiny originals, fakes from the full
        # repo. The two scans must agree on the speaker string, or a book would
        # sit on both sides of the speaker-disjoint split.
        records = (manifests.scan_mlaad_tiny(Path(args.data), kinds=("original",))
                   + manifests.scan_mlaad(Path(args.fake_data)))
        corpus = "mlaad_paired"
    else:
        records = manifests.scan_mlaad_tiny(Path(args.data))
        corpus = "mlaad_tiny"
    if not records:
        raise SystemExit(f"no audio under {args.data}"
                         + (f" / {args.fake_data}" if args.fake_data else ""))
    print(f"scanned {len(records)} records ({corpus})", flush=True)

    sp = build_splits(records, seed=args.seed, arm=args.arm,
                      de_train_fraction=args.de_train_fraction)
    match_info = None
    if args.arm == "size_match":
        fit, match_info = size_matched_fit(sp["fit"], sp["de_train"],
                                           args.train_cap, seed=args.seed)
        print("size match:", match_info, flush=True)
    else:
        fit = cap_balanced(sp["fit"], args.train_cap, seed=args.seed)
    val = cap_balanced(sp["val"], args.eval_cap // 2, seed=args.seed + 1)
    matched = cap_balanced(sp["matched"], args.eval_cap, seed=args.seed + 2)
    shifted = cap_balanced(sp["shifted"], args.eval_cap, seed=args.seed + 3)

    split_summary = {k: describe(k, v)
                     for k, v in (("fit", fit), ("val", val),
                                  ("matched", matched), ("shifted", shifted))}
    for s in split_summary.values():
        print("  ", s, flush=True)

    problems = manifests.validate_manifest(fit + val + matched + shifted)
    if problems:
        print("WARNING manifest:", problems, flush=True)

    feature = args.feature or ("mel" if args.model == "melcnn" else "wave")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifests.write_manifest(records, out_dir / "manifest.csv")

    if args.checkpoint:
        # Re-scoring an existing model with a second codec must not retrain:
        # the point of the codec sweep is to hold the model fixed.
        ckpt = Path(args.checkpoint)
        print(f"evaluating checkpoint {ckpt} (no training)", flush=True)
        train_result = {"checkpoint": str(ckpt), "best_val_eer": None,
                        "reused_checkpoint": True}
    else:
        print(f"training {args.model} on {len(fit)} utterances "
              f"({args.epochs} epochs, device={args.device})", flush=True)
        # Per model AND seed: a shared "train" directory silently overwrote the
        # seed-0 and seed-1 checkpoints with seed 2's, and `train_s<seed>` did
        # the same across detectors when one --out held several models, so the
        # earlier checkpoints could not be re-scored without retraining.
        train_result = train.train_one(
            args.model, fit, val,
            out_dir / f"train_{args.model}_{args.arm}_s{args.seed}",
            seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
            lr=args.lr, patience=args.patience, num_workers=args.workers,
            feature=feature, recipe=args.recipe, device=args.device, arm=args.arm,
        )
        print("best val EER:", train_result["best_val_eer"], flush=True)

    model, device = train.load_checkpoint(
        args.model, Path(train_result["checkpoint"]), device=args.device)

    print(f"evaluating four cells with codec={args.codec}", flush=True)
    result = evaluate.evaluate_four_cell(
        model, matched, shifted, device, codec=args.codec, seed=args.seed,
        feature=feature)
    if args.corpus_tag:
        corpus = f"{corpus}_{args.corpus_tag}"
    if args.arm != "clean":
        corpus = f"{corpus}_{args.arm}"
    result.update({
        "synthetic": False,
        "corpus": corpus,
        "arm": args.arm,
        "accent_mode": "language",
        "speaker_proxy": "audiobook",
        "model": args.model,
        "seed": args.seed,
        "splits": split_summary,
        "size_match": match_info,
        "train": {k: v for k, v in train_result.items() if k != "history"},
        "elapsed_seconds": round(time.time() - t0, 1),
    })
    # The secondary-gate arms share a directory but not a name: the plain and
    # accent runs of one seed would otherwise overwrite each other.
    tag = "" if args.arm == "clean" else f"_{args.arm}"
    path = out_dir / f"fourcell_{args.model}_{args.codec}{tag}_s{args.seed}.json"
    evaluate.write_result(result, path)
    print("wrote", path, flush=True)
    for cell, m in result["metrics"].items():
        print(f"  {cell}: EER {m['eer']:.2f}%  AUC {m['auc']:.4f}  "
              f"n={m['n']}", flush=True)
    b = result["bootstrap"]
    print(f"  d_acc={b['point']['d_acc']:.3f} d_ch={b['point']['d_ch']:.3f} "
          f"d_int={b['point']['d_int']:.3f} "
          f"ci_int={b['ci']['d_int']} verdict={result['gate']['verdict']}",
          flush=True)


if __name__ == "__main__":
    main()
