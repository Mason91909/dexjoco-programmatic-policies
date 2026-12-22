#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m ruff check zero_setup tests scripts
python -m pytest -q
python -m zero_setup.summary
python -m zero_setup.summary --source
python -m zero_setup.paired
python -m scripts.report_suite
