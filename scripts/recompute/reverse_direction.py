#!/usr/bin/env python3
"""F-14: the reverse accent direction -- train on German, test on English/DE.

The main design trains on English and shifts to German.  This mirrors it
exactly with the roles swapped: the German books are split by book into fit /
val / held-out, and every English book is held out as the shifted cell.  A
large d_int in the same direction as the main run means the interaction is a
property of the training language, not of the particular en->de split.

    python3 scripts/recompute/reverse_direction.py --seed 0
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from py import config, evaluate, manifests, pilot, train  # noqa: E402


def build_splits_reverse(records, seed=0, test_fraction=0.2):
    """Mirror of pilot.build_splits(arm="clean") with de as the fitted side."""
    de = [r for r in records if r.lang == "de"]
    en = [r for r in records if r.lang == "en"]
    books = sorted({r.speaker for r in de})
    rng = random.Random(seed)
    rng.shuffle(books)
    n_test = max(1, int(round(len(books) * test_fraction)))
    test_books = set(books[:n_test])
    de_train = [r for r in de if r.speaker not in test_books]
    de_test = [r for r in de if r.speaker in test_books]
    train_books = sorted({r.speaker for r in de_train})
    rng.shuffle(train_books)
    n_val = max(1, int(round(len(train_books) * 0.2)))
    val_books = set(train_books[:n_val])
    fit = [r for r in de_train if r.speaker not in val_books]
    val = [r for r in de_train if r.speaker in val_books]
    return {"fit": fit, "val": val, "matched": de_test, "shifted": en,
            "test_books": len(test_books), "train_books": len(train_books),
            "val_books": len(val_books)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="melcnn")
    ap.add_argument("--codec", default="g711_alaw")
    ap.add_argument("--train-cap", type=int, default=3000)
    ap.add_argument("--eval-cap", type=int, default=600)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default="results/recompute/reverse")
    args = ap.parse_args()

    t0 = time.time()
    records = manifests.scan_mlaad_tiny(Path(config.DATA_DIR / "mlaad_tiny"))
    sp = build_splits_reverse(records, seed=args.seed)
    fit = pilot.cap_balanced(sp["fit"], args.train_cap, seed=args.seed)
    val = pilot.cap_balanced(sp["val"], args.eval_cap // 2, seed=args.seed + 1)
    matched = pilot.cap_balanced(sp["matched"], args.eval_cap, seed=args.seed + 2)
    shifted = pilot.cap_balanced(sp["shifted"], args.eval_cap, seed=args.seed + 3)
    print(f"reverse seed={args.seed} fit={len(fit)} matched={len(matched)} "
          f"shifted={len(shifted)}", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    feature = "mel" if args.model == "melcnn" else "wave"
    result = train.train_one(
        args.model, fit, val,
        out_dir / f"train_{args.model}_reverse_s{args.seed}",
        seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, patience=args.patience, num_workers=args.workers,
        feature=feature, device=args.device, arm="reverse")
    print("best val EER:", result["best_val_eer"], flush=True)
    model, device = train.load_checkpoint(
        args.model, Path(result["checkpoint"]), device=args.device)
    fc = evaluate.evaluate_four_cell(
        model, matched, shifted, device, codec=args.codec, seed=args.seed,
        feature=feature)
    fc.update({"corpus": "mlaad_tiny_reverse", "arm": "reverse",
               "train_language": "de", "model": args.model, "seed": args.seed,
               "train": {k: v for k, v in result.items() if k != "history"},
               "elapsed_seconds": round(time.time() - t0, 1)})
    path = out_dir / f"fourcell_{args.model}_{args.codec}_reverse_s{args.seed}.json"
    evaluate.write_result(fc, path)
    print("wrote", path, flush=True)
    for c, m in fc["metrics"].items():
        print(f"  {c}: EER {m['eer']:.2f}% n={m['n']}", flush=True)
    b = fc["bootstrap"]["point"]
    print(f"  d_int={b['d_int']:.3f} verdict={fc['gate']['verdict']}", flush=True)


if __name__ == "__main__":
    main()
