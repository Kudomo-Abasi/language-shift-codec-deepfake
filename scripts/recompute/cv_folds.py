#!/usr/bin/env python3
"""F-5: five-fold speaker-disjoint cross-validation of the four-cell design.

Folds are assigned per language by hashing the book name, so the same book is
never in both a fold's test side and its fit side, and every book lands in
exactly one test fold.  Both the English (matched) and German (shifted) cells
rotate across folds, so the interaction is not conditioned on one split.

    python3 scripts/recompute/cv_folds.py --fold 0 --seed 0
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from py import config, evaluate, manifests, pilot, train  # noqa: E402

N_FOLDS = 5


def fold_of(book: str) -> int:
    return int(hashlib.md5(book.encode()).hexdigest(), 16) % N_FOLDS


def build_fold(records, fold, seed, val_fraction=0.2):
    en = [r for r in records if r.lang == "en"]
    de = [r for r in records if r.lang == "de"]
    en_test = [r for r in en if fold_of(r.speaker) == fold]
    de_test = [r for r in de if fold_of(r.speaker) == fold]
    en_fit = [r for r in en if fold_of(r.speaker) != fold]
    de_fit = [r for r in de if fold_of(r.speaker) != fold]
    # Validation books are carved from the fit side only, and never the ones
    # whose book would sit in this fold's test set.
    fit_records = en_fit + de_fit
    books = sorted({r.speaker for r in fit_records})
    ranked = sorted(books, key=lambda b: hashlib.md5(
        f"{seed}-{b}".encode()).hexdigest())
    n_val = max(1, int(round(len(ranked) * val_fraction)))
    val_books = set(ranked[:n_val])
    fit = [r for r in fit_records if r.speaker not in val_books]
    val = [r for r in fit_records if r.speaker in val_books]
    return {"fit": fit, "val": val, "matched": en_test, "shifted": de_test}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="melcnn")
    ap.add_argument("--codec", default="g711_alaw")
    ap.add_argument("--train-cap", type=int, default=3000)
    ap.add_argument("--eval-cap", type=int, default=600)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default="results/recompute/cv")
    args = ap.parse_args()

    t0 = time.time()
    records = manifests.scan_mlaad_tiny(Path(config.DATA_DIR / "mlaad_tiny"))
    sp = build_fold(records, args.fold, args.seed)
    fit = pilot.cap_balanced(sp["fit"], args.train_cap, seed=args.seed)
    val = pilot.cap_balanced(sp["val"], args.eval_cap // 2, seed=args.seed + 1)
    matched = pilot.cap_balanced(sp["matched"], args.eval_cap, seed=args.seed + 2)
    shifted = pilot.cap_balanced(sp["shifted"], args.eval_cap, seed=args.seed + 3)
    print(f"fold={args.fold} fit={len(fit)} val={len(val)} "
          f"matched={len(matched)} shifted={len(shifted)}", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    feature = "mel" if args.model == "melcnn" else "wave"
    result = train.train_one(
        args.model, fit, val,
        out_dir / f"train_{args.model}_cv{args.fold}_s{args.seed}",
        seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, patience=args.patience, num_workers=args.workers,
        feature=feature, device=args.device, arm=f"cv{args.fold}")
    print("best val EER:", result["best_val_eer"], flush=True)
    model, device = train.load_checkpoint(
        args.model, Path(result["checkpoint"]), device=args.device)
    fc = evaluate.evaluate_four_cell(
        model, matched, shifted, device, codec=args.codec, seed=args.seed,
        feature=feature)
    fc.update({"corpus": "mlaad_tiny_cv", "arm": "cv", "fold": args.fold,
               "model": args.model, "seed": args.seed,
               "train": {k: v for k, v in result.items() if k != "history"},
               "elapsed_seconds": round(time.time() - t0, 1)})
    path = out_dir / f"fourcell_{args.model}_{args.codec}_cv{args.fold}_s{args.seed}.json"
    evaluate.write_result(fc, path)
    print("wrote", path, flush=True)
    for c, m in fc["metrics"].items():
        print(f"  {c}: EER {m['eer']:.2f}% n={m['n']}", flush=True)
    print(f"  d_int={fc['bootstrap']['point']['d_int']:.3f}", flush=True)


if __name__ == "__main__":
    main()
