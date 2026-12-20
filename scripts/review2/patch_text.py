#!/usr/bin/env python3
"""Apply review-2 text edits to the thesis source, one checked replacement at
a time.  Every `old` must occur exactly once, or the whole batch aborts and the
file is left untouched.

    python3 scripts/review2/patch_text.py BATCH_FILE.py
A batch file defines EDITS = [(old, new), ...] and optionally FILE.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "paper/thesis-humanized.tex"


def apply(path: Path, edits) -> None:
    text = path.read_text(encoding="utf-8")
    for i, (old, new) in enumerate(edits):
        n = text.count(old)
        if n != 1:
            raise SystemExit(f"edit {i}: found {n} times:\n{old[:200]}")
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")
    print(f"{path.name}: {len(edits)} edits applied")


if __name__ == "__main__":
    ns = runpy.run_path(sys.argv[1])
    apply(Path(ns.get("FILE", DEFAULT)), ns["EDITS"])
