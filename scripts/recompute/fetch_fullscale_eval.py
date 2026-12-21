#!/usr/bin/env python3
"""Fetch only the full-MLAAD fake files that the full-scale test splits use
(review 2, item 7).

The full-scale paired corpus was not retained, but every run's manifest was,
and the splits are a deterministic function of the manifest and the seed. This
rebuilds the matched and shifted test splits for seeds 0-2, checks them
against the split statistics recorded in each four-cell result, and downloads
the fake files they name (about 6,800) at the revision that was live when the
corpus was first downloaded (2026-10-22). Real-class audio comes from the
retained MLAAD-tiny originals.

    python3 scripts/recompute/fetch_fullscale_eval.py [--list-only]

Needs a Hugging Face token that has accepted the MLAAD gate, in
~/.cache/huggingface/token or HF_TOKEN. The token is never printed.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from py import pilot  # noqa: E402
from py.manifests import Record  # noqa: E402

REPO = "mueller91/MLAAD"
REVISION = "96d2eb9083cf8d9d075164d4cd711d88df4bec7d"   # Appendix C.6
PREFIX = "data/mlaad_full/"
EVAL_CAP = 1200
SEEDS = (0, 1, 2)
MODELS = ("melcnn", "lcnn")


def records(model: str):
    return records_from(ROOT / f"results/pilot/{model}/g711_alaw/manifest.csv")


def records_from(path: Path):
    return [Record(utt_id=r["utt_id"], path=r["path"], label=int(r["label"]),
                   speaker=r["speaker"], lang=r["lang"], accent=r["accent"],
                   dataset=r["dataset"], generator=r["generator"])
            for r in csv.DictReader(path.open(encoding="utf-8"))]


def test_splits(recs, seed):
    sp = pilot.build_splits(recs, seed=seed, arm="clean")
    return (pilot.cap_balanced(sp["matched"], EVAL_CAP, seed=seed + 2),
            pilot.cap_balanced(sp["shifted"], EVAL_CAP, seed=seed + 3))


def stats(x):
    return {"n": len(x), "n_bona": sum(r.label == 0 for r in x),
            "n_speakers": len({r.speaker for r in x}),
            "n_generators": len({r.generator for r in x if r.label == 1})}


def needed() -> list[str]:
    want = set()
    for m in MODELS:
        recs = records(m)
        for s in SEEDS:
            matched, shifted = test_splits(recs, s)
            rec = json.load(open(ROOT / f"results/pilot/{m}/g711_alaw/"
                                        f"fourcell_{m}_g711_alaw_s{s}.json"))["splits"]
            for name, split in (("matched", matched), ("shifted", shifted)):
                got = stats(split)
                exp = {k: rec[name][k] for k in got}
                if got != exp:
                    sys.exit(f"{m} seed {s} {name}: rebuilt {got} != recorded {exp}")
            want |= {r.path for r in matched + shifted if r.dataset == "mlaad"}
    return sorted(want)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    paths = needed()
    missing = [p for p in paths if not (ROOT / p).exists()]
    print(f"splits match the recorded statistics; {len(paths)} fake files, "
          f"{len(missing)} not on disk", flush=True)
    if args.list_only or not missing:
        return 0

    from huggingface_hub import hf_hub_download
    token = os.environ.get("HF_TOKEN") or None   # else the saved login
    dest = ROOT / PREFIX

    def fetch(p: str):
        name = p[len(PREFIX):]
        for attempt in range(6):
            try:
                hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION,
                                local_dir=dest, token=token)
                return None
            except Exception as e:   # network blips; a gate refusal repeats
                last = e
                time.sleep(min(60, 5 * 2 ** attempt))
        return f"{name}: {type(last).__name__}: {last}"

    done, errors = 0, []
    with ThreadPoolExecutor(args.workers) as pool:
        for err in pool.map(fetch, missing):
            done += 1
            if err:
                errors.append(err)
                if len(errors) == 1:
                    print("first error:", err[:300], flush=True)
            if done % 250 == 0:
                print(f"{done}/{len(missing)} ({len(errors)} errors)", flush=True)
    left = [p for p in paths if not (ROOT / p).exists()]
    print(f"fetched; {len(left)} still missing, {len(errors)} errors", flush=True)
    return 1 if left else 0


if __name__ == "__main__":
    raise SystemExit(main())
