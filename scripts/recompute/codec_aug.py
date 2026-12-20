#!/usr/bin/env python3
"""F-9: joint codec + accent augmentation arm.

The accent arm (English fit set plus the German training books) is trained with
each training utterance also seen once through the G.711 channel: the fit set
is duplicated, with the copy's path pointing at the codec twin.  The clean
evaluation protocol is untouched, so A/B/C/D are directly comparable with the
unaugmented accent arm.

    python3 scripts/recompute/codec_aug.py --seed 0
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from py import codecs, config, evaluate, manifests, pilot, train  # noqa: E402


def codec_twin(rec, codec):
    path = codecs.channel_path(Path(rec.path), codec, seed=0)
    return dataclasses.replace(rec, path=str(path),
                               utt_id=rec.utt_id + f"__{codec}")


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
    ap.add_argument("--out", default="results/recompute/codec_aug")
    args = ap.parse_args()

    t0 = time.time()
    records = manifests.scan_mlaad_tiny(Path(config.DATA_DIR / "mlaad_tiny"))
    sp = pilot.build_splits(records, seed=args.seed, arm="accent")
    fit = pilot.cap_balanced(sp["fit"], args.train_cap, seed=args.seed)
    val = pilot.cap_balanced(sp["val"], args.eval_cap // 2, seed=args.seed + 1)
    matched = pilot.cap_balanced(sp["matched"], args.eval_cap, seed=args.seed + 2)
    shifted = pilot.cap_balanced(sp["shifted"], args.eval_cap, seed=args.seed + 3)

    print(f"transcoding {len(fit)} training utterances through {args.codec}",
          flush=True)
    twins = []
    for i, rec in enumerate(fit):
        twins.append(codec_twin(rec, args.codec))
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(fit)} ({time.time() - t0:.0f}s)", flush=True)
    fit_aug = fit + twins
    print(f"fit n={len(fit)} -> {len(fit_aug)} with codec twins "
          f"({time.time() - t0:.0f}s)", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    feature = "mel" if args.model == "melcnn" else "wave"
    result = train.train_one(
        args.model, fit_aug, val,
        out_dir / f"train_{args.model}_codec_aug_s{args.seed}",
        seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, patience=args.patience, num_workers=args.workers,
        feature=feature, device=args.device, arm="codec_aug")
    print("best val EER:", result["best_val_eer"], flush=True)
    model, device = train.load_checkpoint(
        args.model, Path(result["checkpoint"]), device=args.device)
    fc = evaluate.evaluate_four_cell(
        model, matched, shifted, device, codec=args.codec, seed=args.seed,
        feature=feature)
    fc.update({"corpus": "mlaad_tiny_codec_aug", "arm": "codec_aug",
               "train_n_clean": len(fit), "train_n_augmented": len(fit_aug),
               "model": args.model, "seed": args.seed,
               "train": {k: v for k, v in result.items() if k != "history"},
               "elapsed_seconds": round(time.time() - t0, 1)})
    path = out_dir / f"fourcell_{args.model}_{args.codec}_codec_aug_s{args.seed}.json"
    evaluate.write_result(fc, path)
    print("wrote", path, flush=True)
    for c, m in fc["metrics"].items():
        print(f"  {c}: EER {m['eer']:.2f}% n={m['n']}", flush=True)
    print(f"  d_int={fc['bootstrap']['point']['d_int']:.3f}", flush=True)


if __name__ == "__main__":
    main()
