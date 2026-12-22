#!/usr/bin/env bash
# Re-run from the repository root after installing .[sim,data] and preparing templates.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${1:-runs/reproduction}
workers=${WORKERS:-2}
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

for first in 99000 99300; do
    python -m zero_setup.evaluate --tasks hammer mouse microwave assembly \
        --start "$first" --count 100 --workers "$workers" --output "$root/main"
done
python -m zero_setup.summary --protocol main --runs "$root/main" --csv "$root/main.csv"

for mode in push click; do
    python -m zero_setup.evaluate --tasks mouse --mouse-mode "$mode" \
        --start 99500 --count 100 --workers "$workers" --output "$root/$mode"
done
python -m zero_setup.summary --protocol mouse --runs "$root/push" "$root/click" \
    --csv "$root/mouse.csv"
