"""Finish the full-MLAAD fake download with more parallel workers.

`vast_fullscale.sh` fetches the 24k fake files with `HF_WORKERS` (default 8)
threads inside `hf_hub_download`, which is latency-bound: each file costs one
metadata round-trip on top of its own transfer, so eight workers leave the
box's ~3 Gbps link almost idle.  On 2026-10-22 that measured 1.7 files/s, which
is three hours of downloading for a two-hour training run.

This script is the same download, unchanged in what it fetches, with the worker
count as an argument and a progress line every 500 files.  Files already on
disk are re-verified by `hf_hub_download` and skipped, so re-running it after an
interruption resumes rather than restarts.

    python3 scripts/vast_fetch_fakes.py 32
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

LANGS = os.environ.get("LANGS", "en de").split()
TARGET = Path("data/mlaad_full")
GENS_FILE = Path("logs/generators.txt")
COUNTER = Path("logs/fetch_counter.txt")


def generator_list(api: HfApi) -> list[str]:
    """The generator set the run is pinned to, or the en-and-de intersection."""
    if GENS_FILE.exists():
        gens = [g.strip() for g in GENS_FILE.read_text().splitlines() if g.strip()]
        if gens:
            return gens
    available = {}
    for lang in LANGS:
        files = api.list_repo_tree("mueller91/MLAAD", path_in_repo=f"fake/{lang}",
                                   repo_type="dataset", recursive=False)
        available[lang] = {f.path.split("/")[-1] for f in files
                           if getattr(f, "path", "").count("/") == 2}
    shared = sorted(set.intersection(*available.values()))
    return shared[:int(os.environ.get("MAX_GENS", "12"))]


def main() -> None:
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    api = HfApi(token=os.environ["HF_TOKEN"])
    gens = generator_list(api)
    print(f"generators ({len(gens)}): {', '.join(gens)}", flush=True)

    wanted: list[str] = []
    for lang in LANGS:
        for g in gens:
            for f in api.list_repo_tree("mueller91/MLAAD",
                                        path_in_repo=f"fake/{lang}/{g}",
                                        repo_type="dataset", recursive=True):
                if getattr(f, "size", None) is not None:
                    wanted.append(f.path)
    print(f"files to fetch: {len(wanted)}", flush=True)
    # A partial run must not look complete to the caller: the shell script
    # treats `data/mlaad_full/fake` existing as "the corpus is here".
    COUNTER.write_text(f"0/{len(wanted)}\n")

    done = failed = 0

    def fetch(path: str, tries: int = 6) -> bool:
        for attempt in range(tries):
            try:
                hf_hub_download("mueller91/MLAAD", path, repo_type="dataset",
                                local_dir=str(TARGET))
                return True
            except Exception as e:  # noqa: BLE001 - retried, then reported
                if attempt == tries - 1:
                    print(f"FAILED {path}: {e}", flush=True)
                    return False
                time.sleep(min(120, 5 * 2 ** attempt))
        return False

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for ok in ex.map(fetch, wanted):
            done += 1
            failed += (not ok)
            if done % 500 == 0:
                rate = done / max(1e-9, time.time() - t0)
                print(f"  fetched {done}/{len(wanted)} ({failed} failed, "
                      f"{rate:.1f} files/s)", flush=True)
                COUNTER.write_text(f"{done}/{len(wanted)}\n")

    print(f"download complete: {done - failed} ok, {failed} failed", flush=True)
    COUNTER.write_text(f"{done - failed}/{len(wanted)}\n")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
