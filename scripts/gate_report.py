#!/usr/bin/env python3
"""Summarise the secondary gate's arms from the result JSONs.

Reads ``results/gate/<model>/<codec>/fourcell_*_<arm>_s<seed>.json`` and prints,
per arm, the cell A and cell C EER per seed with the seed mean and sample
standard deviation, the training-set composition each arm's split report
records, and the arm-to-arm differences the gate is defined on.

    python3 scripts/gate_report.py                     # melcnn, g711_alaw
    python3 scripts/gate_report.py --model lcnn

Nothing here recomputes a metric: every number is read from a file the
training code wrote.  A missing arm is reported as missing rather than
silently skipped, because the gate compares arms and an absent one makes the
comparison impossible.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARMS = ("gate_plain", "size_match", "accent")
CELLS = ("A", "C")


def load(model: str, codec: str) -> dict[str, list[dict]]:
    out = ROOT / "results" / "gate" / model / codec
    arms: dict[str, list[dict]] = {a: [] for a in ARMS}
    for path in sorted(out.glob("fourcell_*.json")):
        rec = json.loads(path.read_text())
        arm = rec.get("arm")
        if arm not in arms:
            continue
        if rec.get("synthetic"):
            continue
        arms[arm].append(rec)
    return arms


def mean_sd(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="melcnn")
    ap.add_argument("--codec", default="g711_alaw")
    args = ap.parse_args()

    arms = load(args.model, args.codec)
    missing = [a for a in ARMS if not arms[a]]
    if missing:
        print(f"missing arm(s): {', '.join(missing)}")
    print(f"{args.model} / {args.codec}")

    per_arm: dict[str, dict[str, tuple[float, float]]] = {}
    for arm in ARMS:
        runs = sorted(arms[arm], key=lambda r: r["seed"])
        if not runs:
            continue
        print(f"\n{arm}  ({len(runs)} seed(s))")
        for cell in CELLS:
            vals = [r["metrics"][cell]["eer"] for r in runs]
            m, s = mean_sd(vals)
            per_arm.setdefault(arm, {})[cell] = (m, s)
            seeds = ", ".join(f"{v:.2f}" for v in vals)
            print(f"  cell {cell}: mean {m:6.2f}  sd {s:5.2f}   per seed: {seeds}")
        fit = runs[0]["splits"]["fit"]
        share = 100.0 * fit["n_bona"] / fit["n"]
        print(f"  training set: n {fit['n']}  bona {fit['n_bona']} "
              f"({share:.0f}%)  spoof {fit['n_spoof']}")

    def diff(a: str, b: str, cell: str = "C") -> None:
        if a in per_arm and b in per_arm:
            d = per_arm[a][cell][0] - per_arm[b][cell][0]
            print(f"\ncell {cell}: {a} - {b} = {d:+.2f} points")

    print("\n--- gate contrasts (positive = the first arm is worse) ---")
    diff("accent", "gate_plain")
    diff("size_match", "gate_plain")
    diff("accent", "size_match")
    print("\nThe pre-registered gate is cell C: accent vs gate_plain, >= 3.0 points.")
    print("The size_match arm is the control for training size, not a second gate.")


if __name__ == "__main__":
    main()
