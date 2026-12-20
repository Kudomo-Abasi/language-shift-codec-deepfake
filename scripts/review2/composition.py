#!/usr/bin/env python3
"""Advisor review 2 (2026-12-20), items 5 and 14.

Item 5: exact per-class, per-language counts of every gate arm's training set
and evaluation cells, and a leakage check between the gate's training books and
its held-out evaluation books.  The splits are rebuilt from the full-scale gate
manifest with the same functions the runs used, and each rebuilt split is
checked against the summary the run itself recorded, so a reconstruction that
drifted would fail loudly instead of reporting the wrong counts.

Item 14: one canonical table of every full-scale run's training budget, read
from the config.json / metrics.json each run wrote beside its checkpoint.

    python3 scripts/review2/composition.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from py import manifests, pilot  # noqa: E402

OUT = ROOT / "results/review2"
GATE = ROOT / "results/gate/melcnn/g711_alaw"
TRAIN_CAP, EVAL_CAP = 4000, 1200


def counts(records):
    c = Counter((r.lang, r.label) for r in records)
    return {
        "n": len(records),
        "en_bona": c[("en", 0)], "en_spoof": c[("en", 1)],
        "de_bona": c[("de", 0)], "de_spoof": c[("de", 1)],
        "books": len({r.speaker for r in records}),
    }


def rebuild(records, arm, seed):
    sp = pilot.build_splits(records, seed=seed, arm=arm)
    if arm == "size_match":
        fit, _ = pilot.size_matched_fit(sp["fit"], sp["de_train"], TRAIN_CAP,
                                        seed=seed)
    else:
        fit = pilot.cap_balanced(sp["fit"], TRAIN_CAP, seed=seed)
    val = pilot.cap_balanced(sp["val"], EVAL_CAP // 2, seed=seed + 1)
    matched = pilot.cap_balanced(sp["matched"], EVAL_CAP, seed=seed + 2)
    shifted = pilot.cap_balanced(sp["shifted"], EVAL_CAP, seed=seed + 3)
    return fit, val, matched, shifted


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # read_manifest keeps every field as text; the label must be the int the
    # runs used, or every record lands in a third class.
    from dataclasses import replace
    records = [replace(r, label=int(r.label))
               for r in manifests.read_manifest(GATE / "manifest.csv")]
    rows, leaks = [], []
    for arm in ("gate_plain", "size_match", "accent"):
        for seed in (0, 1, 2):
            fit, val, matched, shifted = rebuild(records, arm, seed)
            res = json.loads((GATE / f"fourcell_melcnn_g711_alaw_{arm}_s{seed}.json").read_text())
            rec = res["splits"]
            for name, part in (("fit", fit), ("val", val), ("matched", matched),
                               ("shifted", shifted)):
                mine = pilot.describe(name, part)
                theirs = rec[name]
                for k in ("n", "n_bona", "n_spoof", "n_speakers"):
                    if mine[k] != theirs[k]:
                        raise SystemExit(f"{arm} s{seed} {name} {k}: rebuilt "
                                         f"{mine[k]} != recorded {theirs[k]}")
            train_books = {r.speaker for r in fit} | {r.speaker for r in val}
            eval_books = {r.speaker for r in matched} | {r.speaker for r in shifted}
            overlap = sorted(train_books & eval_books)
            utt_overlap = len({r.utt_id for r in fit + val}
                              & {r.utt_id for r in matched + shifted})
            leaks.append({"arm": arm, "seed": seed, "book_overlap": len(overlap),
                          "utt_overlap": utt_overlap})
            row = {"arm": arm, "seed": seed}
            for name, part in (("fit", fit), ("matched", matched),
                               ("shifted", shifted)):
                for k, v in counts(part).items():
                    row[f"{name}_{k}"] = v
            f = row
            f["fit_bona_share"] = round(
                (f["fit_en_bona"] + f["fit_de_bona"]) / f["fit_n"], 4)
            rows.append(row)

    # The main (clean-arm) design, same manifest, for the main four-cell table.
    main_rows = []
    for seed in (0, 1, 2):
        fit, val, matched, shifted = rebuild(records, "clean", seed)
        r = {"seed": seed}
        for name, part in (("fit", fit), ("matched", matched), ("shifted", shifted)):
            for k, v in counts(part).items():
                r[f"{name}_{k}"] = v
        tb = {x.speaker for x in fit + val}
        eb = {x.speaker for x in matched + shifted}
        r["book_overlap"] = len(tb & eb)
        main_rows.append(r)

    # Item 14: training budgets.
    budgets = []
    for d in sorted((ROOT / "results/pilot").glob("*/g711_alaw/train_*")) + \
            sorted(GATE.glob("train_*")):
        cfg = json.loads((d / "config.json").read_text())
        met = json.loads((d / "metrics.json").read_text())
        hist = met["history"]
        best_epoch = min(hist, key=lambda h: h["val_eer"])["epoch"] + 1
        budgets.append({
            "run": str(d.relative_to(ROOT / "results")),
            "model": cfg["model"], "arm": cfg.get("arm", "clean"),
            "seed": cfg["seed"], "lr": cfg["lr"],
            "weight_decay": cfg["weight_decay"], "batch": cfg["batch_size"],
            "max_epochs": cfg["epochs"], "epochs_run": met["epochs_run"],
            "best_epoch": best_epoch,
            "stopped_early": met["epochs_run"] < cfg["epochs"],
            "best_val_eer": round(met["best_val_eer"], 2),
            "feature": cfg["feature"], "augment": bool(cfg.get("augment")),
            "n_train": cfg["n_train"],
        })

    out = {"gate": rows, "leakage": leaks, "main": main_rows, "budgets": budgets}
    (OUT / "composition.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"leakage": leaks, "main": main_rows}, indent=1))
    for r in rows:
        print(r["arm"], r["seed"], "fit", r["fit_en_bona"], r["fit_de_bona"],
              r["fit_en_spoof"], r["fit_de_spoof"], "bona share",
              r["fit_bona_share"], "| shifted", r["shifted_de_bona"],
              r["shifted_de_spoof"], r["shifted_books"])
    for b in budgets:
        print(b)


if __name__ == "__main__":
    main()
