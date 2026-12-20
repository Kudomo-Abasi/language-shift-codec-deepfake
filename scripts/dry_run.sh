#!/usr/bin/env bash
# Instrument check on a synthetic corpus.  Runs on CPU in ~15 s.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m py.dry_run
python3 -m unittest discover -s tests -v
