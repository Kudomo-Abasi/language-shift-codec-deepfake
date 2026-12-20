"""Command-line entry points.

    python -m py.run manifest  --dataset mlaad --root data/MLAAD --out manifests/mlaad.csv
    python -m py.run split     --manifest manifests/all.csv --out-dir manifests
    python -m py.run train     --train manifests/train.csv --val manifests/val.csv \
                               --model aasist --seed 0 --out results/train/aasist_s0
    python -m py.run evaluate  --checkpoint results/train/aasist_s0/best.pt \
                               --model aasist --matched manifests/matched.csv \
                               --shifted manifests/shifted.csv --codec g711_alaw \
                               --out results/eval/aasist_s0_g711.json
    python -m py.run gate      --result results/eval/aasist_s0_g711.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from . import config
from .evaluate import evaluate_four_cell, write_result
from .gate import decide
from .manifests import (accent_group, build_manifest, read_manifest,
                        split_by_speaker, write_manifest)
from .train import load_checkpoint, train_one


def _cmd_manifest(args) -> None:
    records = build_manifest(args.dataset, Path(args.root))
    write_manifest(records, Path(args.out))
    print(f"{args.dataset}: {len(records)} records -> {args.out}")


def _cmd_split(args) -> None:
    records = read_manifest(Path(args.manifest))
    train, test = split_by_speaker(records, test_fraction=args.test_fraction,
                                   seed=args.seed)
    matched_groups = sorted({accent_group(r, args.accent_mode) for r in train})
    matched = [r for r in test if accent_group(r, args.accent_mode) in matched_groups]
    shifted = [r for r in test if accent_group(r, args.accent_mode) not in matched_groups]

    out = Path(args.out_dir)
    write_manifest(train, out / "train.csv")
    write_manifest(test, out / "test_all.csv")
    write_manifest(matched, out / "matched.csv")
    write_manifest(shifted, out / "shifted.csv")
    print(f"train={len(train)} test={len(test)} "
          f"matched={len(matched)} shifted={len(shifted)} -> {out}")


def _cmd_train(args) -> None:
    train = read_manifest(Path(args.train))
    val = read_manifest(Path(args.val))
    result = train_one(args.model, train, val, Path(args.out), seed=args.seed,
                       epochs=args.epochs, batch_size=args.batch_size,
                       lr=args.lr, num_workers=args.num_workers,
                       arm=args.arm, device=args.device)
    print(json.dumps({"best_val_eer": result["best_val_eer"],
                      "epochs_run": result["epochs_run"]}, indent=2))


def _cmd_evaluate(args) -> None:
    import torch
    matched = read_manifest(Path(args.matched))
    shifted = read_manifest(Path(args.shifted))
    model, device = load_checkpoint(args.model, Path(args.checkpoint), args.device)
    result = evaluate_four_cell(model, matched, shifted, device,
                                codec=args.codec,
                                n_resamples=args.n_resamples, seed=args.seed)
    result["model"] = args.model
    result["checkpoint"] = str(args.checkpoint)
    write_result(result, Path(args.out))
    print(json.dumps(result["gate"], indent=2))


def _cmd_gate(args) -> None:
    data = json.loads(Path(args.result).read_text())
    boot = data.get("bootstrap")
    if boot is None:
        raise SystemExit("result file does not contain a bootstrap section")
    print(json.dumps(decide(boot), indent=2))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="py.run")
    sub = ap.add_subparsers(required=True)

    p = sub.add_parser("manifest")
    p.add_argument("--dataset", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=_cmd_manifest)

    p = sub.add_parser("split")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--accent-mode", default="language",
                   choices=["language", "english_accent"])
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_cmd_split)

    p = sub.add_parser("train")
    p.add_argument("--train", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--model", default="aasist")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=config.LR)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--arm", default="clean")
    p.add_argument("--device", default=None)
    p.add_argument("--out", required=True)
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("evaluate")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--model", default="aasist")
    p.add_argument("--matched", required=True)
    p.add_argument("--shifted", required=True)
    p.add_argument("--codec", default="g711_alaw",
                   choices=sorted(config.CODECS))
    p.add_argument("--n-resamples", type=int, default=config.BOOTSTRAP_RESAMPLES)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--out", required=True)
    p.set_defaults(func=_cmd_evaluate)

    p = sub.add_parser("gate")
    p.add_argument("--result", required=True)
    p.set_defaults(func=_cmd_gate)
    return ap


def main(argv: List[str] = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
