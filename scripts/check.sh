#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m ruff check zero_setup tests scripts
python -m pytest -q
python -m scripts.report_suite
