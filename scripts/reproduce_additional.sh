#!/usr/bin/env bash
# The output directory can be reused after an interrupted run.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${1:-runs/additional}
workers=${WORKERS:-2}
tasks=(water ipad bucket glasses tongs photo hanoi)
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

for mode in policy replay; do
    options=()
    if [[ "$mode" == replay ]]; then options+=(--replay); fi
    for start in 99000 99300; do
        python -m zero_setup.evaluate --tasks "${tasks[@]}" --start "$start" \
            --count 100 --workers "$workers" --output "$root/$mode" "${options[@]}"
    done
done
python -m zero_setup.paired --runs "$root" --output "$root/summary"
