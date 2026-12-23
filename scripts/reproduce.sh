#!/usr/bin/env bash
# One entry point for template preparation, the policy suite and matched controls.
set -euo pipefail
cd "$(dirname "$0")/.."
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python -m scripts.run_suite "$@"
