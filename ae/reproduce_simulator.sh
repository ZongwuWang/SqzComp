#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/simulator"
python3 test.py
python3 run.py
cd "$ROOT"
python3 ae/ae_summarize.py --hardware-only
