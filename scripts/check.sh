#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m ruff check zero_setup tests
python -m pytest -q
python -m zero_setup.summary
python -m zero_setup.summary --source
