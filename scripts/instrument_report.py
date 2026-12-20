"""Per-split and per-attack report for an instrument-check checkpoint.

The question this answers is *where* a failed check failed.  A single EER on
the eval partition mixes thirteen attack families into one number, and the
ASVspoof 2019 LA protocol deliberately puts families in eval that never appear
in train or dev (A07-A19 versus A01-A06).  A detector can therefore look
perfect on dev and score poorly on eval while being correct in every line of
code -- or it can be broken.  The split between "detects these attacks" and
"is blind to those" is what tells the two apart.

Usage
-----
    python3 scripts/instrument_report.py                     # defaults
    python3 scripts/instrument_report.py --checkpoint results/instrument/train_aasist_aug/best.pt
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from py import config, evaluate, manifests, metrics, train  # noqa: E402


def eer_of(scores, labels) -> float:
    return metrics.eer(scores, labels)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.DATA_DIR / "asvspoof2019" / "LA"))
    ap.add_argument("--model", default="aasist")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--checkpoint",
                    default=str(config.RESULTS_DIR / "instrument" / "train_aasist" / "best.pt"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    records = manifests.scan_asvspoof2019_la(Path(args.data))
    if not records:
        raise SystemExit(f"no ASVspoof 2019 LA protocol under {args.data}")
    by_split = defaultdict(list)
    for r in records:
        by_split[manifests.split_of(r)].append(r)

    model, device = train.load_checkpoint(
        args.model, Path(args.checkpoint), device=args.device)

    report = {"checkpoint": str(args.checkpoint), "splits": {}, "attacks": {}}
    for split, rs in by_split.items():
        scored = evaluate.score_records(model, rs, device, feature="wave")
        s = [v["score"] for v in scored.values()]
        y = [v["label"] for v in scored.values()]
        report["splits"][split] = {
            "n": len(rs), "eer": round(eer_of(s, y), 4),
            "auc": round(metrics.auc(s, y), 4),
        }
        print(f"{split:6s} n={len(rs):6d} eer={report['splits'][split]['eer']:.2f}% "
              f"auc={report['splits'][split]['auc']:.4f}", flush=True)
        if split != "eval":
            continue

        bona = [v["score"] for v in scored.values() if v["label"] == 0]
        per_attack = defaultdict(list)
        for r in rs:
            if r.label == 1:
                per_attack[r.generator or "unknown"].append(scored[r.utt_id]["score"])
        print(f"       bonafide mean score {statistics.mean(bona):.4f}", flush=True)
        for gen in sorted(per_attack):
            ss = per_attack[gen]
            report["attacks"][gen] = {
                "n": len(ss), "mean_score": round(statistics.mean(ss), 4),
                "detected": bool(statistics.mean(ss) > 0.5),
            }
            print(f"  {gen:5s} n={len(ss):6d} mean={statistics.mean(ss):.4f} "
                  f"{'detected' if statistics.mean(ss) > 0.5 else 'MISSED'}",
                  flush=True)

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
        print("wrote", args.out)


if __name__ == "__main__":
    main()
