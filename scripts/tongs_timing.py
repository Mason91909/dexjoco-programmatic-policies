"""Exploratory paired timing study. Run `python -m scripts.tongs_timing`.

The audit in scripts.audit_tongs motivated this intervention. Six early hand
blends were tried on 97100, then the selected one was checked on 97101–97109.
The two variants below use new paired scenes and the same native cutoff.
The strict endpoint remains three full open → close → reopen cycles above
the lift threshold before termination, plus native success.
"""

import argparse
import csv
import multiprocessing as mp
import os
import sys
from hashlib import sha256
from pathlib import Path

from scripts.audit_tongs import observed_rollout

SEEDS = range(99800, 99830)
VARIANTS = ("original", "retimed")


def retime(action):
    """Change only the 16 commanded finger angles, using demo indices from zero."""
    import numpy as np

    result = action.copy()
    fingers = result[:, 6:]
    grasp, opened, closed = action[[95, 210, 240], 6:]
    # Soften the initial grasp while the original arm trajectory lifts the tool.
    blend = np.arange(60)[:, None] / 60
    fingers[95:155] = (1 - blend) * grasp + blend * opened
    fingers[155:] = opened
    # Repeat three squeezes. One 40-step cycle spans 0.8 s at 50 Hz.
    weight = np.interp(np.arange(120) % 40, [0, 12, 16, 28, 40], [0, 1, 1, 0, 0])
    fingers[210:330] = opened * (1 - weight[:, None]) + closed * weight[:, None]
    return result


def run(job):
    from zero_setup.controller import read_model

    seed, variant = job
    model = read_model("tongs")
    if variant == "retimed":
        model["action"] = retime(model["action"])
    scores, state, rgb, prefix = observed_rollout(seed, model, prefix_steps=95)
    return {
        "variant": variant,
        **scores,
        "initial_state_sha256": state,
        "first_95_native_actions_sha256": prefix,
        "wrist_sequence_sha256": sha256(str(rgb).encode("ascii")).hexdigest(),
        "template_actions_sha256": sha256(model["action"].astype("<f8").tobytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/tongs-timing.csv"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    jobs = [(seed, variant) for seed in SEEDS for variant in VARIANTS]
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        rows = list(pool.imap(run, jobs, chunksize=1))
    if len({row["model_sha256"] for row in rows}) != 1:
        raise RuntimeError("Tongs source template changed during the timing study")
    # All wrist frames precede the intervention. Fresh EGL processes can produce
    # different pixel digests even on same-seed repeats of the original policy.
    # Keep every pair and report both pixel and physical command agreement.
    for left, right in zip(rows[::2], rows[1::2], strict=True):
        for key in ("seed", "initial_state_sha256"):
            if left[key] != right[key]:
                raise RuntimeError(f"Unpaired {key} at seed {left['seed']}")
        for key in ("wrist_sequence", "first_95_native_actions"):
            match = int(left[f"{key}_sha256"] == right[f"{key}_sha256"])
            left[f"same_{key}"] = right[f"same_{key}"] = match
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for variant in VARIANTS:
        for key in ("native", "lifted_three_presses", "strict", "unstable"):
            count = sum(row[key] for row in rows if row["variant"] == variant)
            print(f"{variant} {key}: {count}/{len(SEEDS)} ({count / len(SEEDS):.1%})")


if __name__ == "__main__":
    main()
