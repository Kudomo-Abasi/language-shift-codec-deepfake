#!/usr/bin/env python3
"""F-15: how utterances are distributed over books (speaker clusters).

Reads a manifest CSV and writes the per-book distribution plus the numbers the
book-balanced sensitivity in analyze_scores.py is built to correct.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path


def iqr(x):
    x = sorted(x)
    n = len(x)
    return [x[int(0.25 * (n - 1))], x[int(0.75 * (n - 1))]]


def stats(values):
    return {"n": len(values), "median": st.median(values), "iqr": iqr(values),
            "min": min(values), "max": max(values),
            "mean": round(st.mean(values), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.manifest)))
    by_book = defaultdict(lambda: {"bona": 0, "spoof": 0})
    by_lang = defaultdict(lambda: defaultdict(lambda: {"bona": 0, "spoof": 0}))
    for r in rows:
        k = "bona" if r["label"] == "0" else "spoof"
        by_book[r["speaker"]][k] += 1
        by_lang[r["lang"]][r["speaker"]][k] += 1
    out = {"corpus": rows[0]["dataset"] if rows else None,
           "n_utterances": len(rows), "n_books": len(by_book)}
    out["utterances_per_book"] = stats([sum(v.values()) for v in by_book.values()])
    out["bona_per_book"] = stats([v["bona"] for v in by_book.values()])
    out["spoof_per_book"] = stats([v["spoof"] for v in by_book.values()])
    out["by_language"] = {}
    for lang, books in sorted(by_lang.items()):
        out["by_language"][lang] = {
            "n_books": len(books),
            "utterances_per_book": stats([sum(v.values()) for v in books.values()]),
            "bona_per_book": stats([v["bona"] for v in books.values()]),
            "spoof_per_book": stats([v["spoof"] for v in books.values()]),
        }
    top = sorted(by_book.items(), key=lambda kv: -sum(kv[1].values()))
    out["largest_books"] = [{"book": b, **v} for b, v in top[:5]]
    out["utterance_share_top5"] = round(
        sum(sum(v.values()) for _, v in top[:5]) / len(rows), 4)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)[:1200])


if __name__ == "__main__":
    main()
