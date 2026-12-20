#!/usr/bin/env python3
"""F-3: the secondary gate re-run under an explicit matched cap.

The stored gate runs compared an English-only arm with an accent arm that was
larger by the German contribution, and the size_match control fixed the total
by adding spoof (changing the class ratio).  This builder fixes both arms at
the same size AND the same class ratio, so the only difference is the accent
of 500 bona-fide utterances:

    accent  3,000 English bona + 500 German bona + 3,000 English spoof
    plain   3,500 English bona              + 3,000 English spoof

Both arms share the same held-out German books (the same shifted cell) and the
same English held-out set, from build_splits(arm="accent").  The reviewer's
example (3,000 EN real + 500 DE real + 3,500 spoof) is honoured in composition
except that 500 spoof is traded for 500 bona so that the two arms are the same
size; the deviation is recorded in the result JSON.

    python3 scripts/recompute/matched_cap_gate.py --arm accent --seed 0
    python3 scripts/recompute/matched_cap_gate.py --arm plain  --seed 0
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from py import config, evaluate, manifests, pilot, train  # noqa: E402

DESIGN = {"n_en_bona": 3000, "n_de_bona": 500, "n_spoof": 3000,
          "plain_extra_bona": 500}


def take(pool, n, seed, tag):
    pool = sorted(pool, key=lambda r: r.utt_id)
    rng = random.Random(f"{seed}-{tag}")
    rng.shuffle(pool)
    if len(pool) < n:
        raise SystemExit(f"pool {tag} has {len(pool)} < {n}")
    return pool[:n]


def matched_fit(sp, arm, seed, design=DESIGN):
    fit = sp["fit"]
    en_bona = [r for r in fit if r.lang == "en" and r.label == 0]
    de_bona = [r for r in fit if r.lang == "de" and r.label == 0]
    en_spoof = [r for r in fit if r.lang == "en" and r.label == 1]
    spoof = take(en_spoof, design["n_spoof"], seed, "spoof")
    if arm == "accent":
        bona = (take(en_bona, design["n_en_bona"], seed, "en_bona")
                + take(de_bona, design["n_de_bona"], seed, "de_bona"))
    elif arm == "plain":
        bona = take(en_bona, design["n_en_bona"] + design["plain_extra_bona"],
                    seed, "plain_bona")
    else:
        raise SystemExit(f"unknown arm {arm!r}")
    return bona + spoof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=("accent", "plain"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="melcnn")
    ap.add_argument("--codec", default="g711_alaw")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default="results/recompute/gate")
    args = ap.parse_args()

    t0 = time.time()
    records = manifests.scan_mlaad_tiny(Path(config.DATA_DIR / "mlaad_tiny"))
    sp = pilot.build_splits(records, seed=args.seed, arm="accent")
    fit = matched_fit(sp, args.arm, args.seed)
    val = pilot.cap_balanced(sp["val"], 300, seed=args.seed + 1)
    matched = pilot.cap_balanced(sp["matched"], 600, seed=args.seed + 2)
    shifted = pilot.cap_balanced(sp["shifted"], 600, seed=args.seed + 3)
    counts = Counter((r.lang, r.label) for r in fit)
    print(f"arm={args.arm} seed={args.seed} fit n={len(fit)} {dict(counts)}",
          flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    arm_tag = f"matched_{args.arm}"
    feature = "mel" if args.model == "melcnn" else "wave"
    result = train.train_one(
        args.model, fit, val, out_dir / f"train_{args.model}_{arm_tag}_s{args.seed}",
        seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, patience=args.patience, num_workers=args.workers,
        feature=feature, device=args.device, arm=arm_tag)
    print("best val EER:", result["best_val_eer"], flush=True)
    model, device = train.load_checkpoint(
        args.model, Path(result["checkpoint"]), device=args.device)
    fc = evaluate.evaluate_four_cell(
        model, matched, shifted, device, codec=args.codec, seed=args.seed,
        feature=feature)
    fc.update({"corpus": "mlaad_tiny_gate", "arm": arm_tag, "model": args.model,
               "seed": args.seed, "design": DESIGN,
               "fit_counts": {f"{k[0]}_{k[1]}": v for k, v in counts.items()},
               "fit_n": len(fit), "train": {k: v for k, v in result.items()
                                            if k != "history"},
               "deviation": "reviewer example 3000 EN + 500 DE + 3500 spoof "
                            "made equal-sized across arms by trading 500 "
                            "spoof-topup for 500 EN bona in the plain arm",
               "elapsed_seconds": round(time.time() - t0, 1)})
    path = out_dir / f"fourcell_{args.model}_{args.codec}_{arm_tag}_s{args.seed}.json"
    evaluate.write_result(fc, path)
    print("wrote", path, flush=True)
    for c, m in fc["metrics"].items():
        print(f"  {c}: EER {m['eer']:.2f}% n={m['n']}", flush=True)
    b = fc["bootstrap"]["point"]
    print(f"  d_int={b['d_int']:.3f} verdict={fc['gate']['verdict']}", flush=True)


if __name__ == "__main__":
    main()
