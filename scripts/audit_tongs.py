"""Audit a fresh 30-seed tongs cohort with the unmodified policy and native cutoff.

Run from the repository root with `python -m scripts.audit_tongs` after preparing
the tongs template. Native scoring counts closures even on the table. Here an
additional strict pass requires native success and three open → close → reopen
cycles in the uninterrupted lifted interval ending at native termination.
Post-action steps start at one. A final release after termination is unobserved.
"""

import argparse
import csv
import multiprocessing as mp
import os
import sys
from hashlib import sha256
from pathlib import Path

SEEDS = range(99700, 99730)


def diagnose(samples):
    """Read each (angle, lifted, native count) exactly once after the rollout."""
    armed = False
    presses = []
    lifted_starts = []
    lifted_presses = []
    releases = []
    first_open = None
    consecutive = 0
    was_lifted = False
    for step, (angle, lifted, count) in enumerate(samples, 1):
        # Independently check the benchmark's count. Never call its scoring methods.
        if angle >= 0.10:
            armed = True
        elif angle <= -0.07 and armed:
            presses.append(step)
            armed = False
        if len(presses) != count:
            raise RuntimeError(f"Native pinch counter disagrees at step {step}")
        consecutive = consecutive + 1 if lifted and count >= 3 else 0
        if lifted and not was_lifted:
            lifted_starts.append(step)
        was_lifted = lifted
        if not lifted:
            lifted_presses.clear()
            releases.clear()
            first_open = None
        elif angle >= 0.10:
            if first_open is None:
                first_open = step
            if len(lifted_presses) > len(releases):
                releases.append(step)  # also arms the next close
        elif angle <= -0.07 and first_open is not None and len(lifted_presses) == len(releases):
            lifted_presses.append(step)

    def steps(values):
        return "|".join(map(str, values))

    return {
        "native_reconstructed": int(consecutive >= 30),
        "native_press_steps": steps(presses),
        "presses_before_first_lift": sum(t < lifted_starts[0] for t in presses)
        if lifted_starts
        else len(presses),
        "lift_start_steps": steps(lifted_starts),
        "final_lift_open_first": first_open,
        "final_lift_press_steps": steps(lifted_presses),
        "final_lift_release_steps": steps(releases),
        "final_lift_presses": len(lifted_presses),
        "final_lift_cycles": len(releases),
    }


def observed_rollout(seed, model=None, *, prefix_steps=0):
    import cv2
    from dexjoco.tasks import CONFIG_MAPPING

    from zero_setup.controller import Controller, model_path
    from zero_setup.sim import TASKS, rollout

    cv2.setNumThreads(1)
    task = TASKS["tongs"]
    program = Controller("tongs", model=model)
    env = CONFIG_MAPPING[task.name]().get_environment(
        policy_mode=True,
        render_mode="rgb_array",
        randomize=True,
        randomize_dynamics=False,
        seed=seed,
    )
    samples = []
    native_step = env.step
    prefix = sha256()

    def observe(action):
        if len(samples) < prefix_steps:
            prefix.update(action.astype("<f8", copy=False).tobytes())
        result = native_step(action)
        raw = env.unwrapped
        angle = float(raw._data.sensor("tongs_joint_0_pos").data[0])
        z = float(raw._data.sensor("tongs_pos").data[2])
        samples.append((angle, z >= raw._lift_z, int(result[-1]["pinch_count"])))
        return result

    try:
        env.step = observe
        row = rollout(env, task, program)
    finally:
        env.step = native_step
        env.close()

    events = diagnose(samples)
    native = row["success"]
    if len(samples) != row["steps"] or (
        not row["unstable"] and native != events["native_reconstructed"]
    ):
        raise RuntimeError(f"Native scoring mismatch for seed {seed}")
    scores = {
        "seed": seed,
        "steps": row["steps"],
        "unstable": int(row["unstable"]),
        "native": int(native),
        "lifted_three_presses": int(native and events["final_lift_presses"] >= 3),
        "strict": int(native and events["final_lift_cycles"] >= 3),
        **events,
        "actions_sha256": row["actions_sha256"],
        "model_sha256": sha256(model_path("tongs").read_bytes()).hexdigest(),
    }
    return scores, row["initial_state_sha256"], row["rgb"], prefix.hexdigest()


def audit(seed):
    return observed_rollout(seed)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/tongs-audit.csv"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        rows = list(pool.imap(audit, SEEDS, chunksize=1))
    if len({row["model_sha256"] for row in rows}) != 1:
        raise RuntimeError("Tongs template changed during the audit")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for key in ("native", "lifted_three_presses", "strict", "unstable"):
        count = sum(row[key] for row in rows)
        print(f"{key}: {count}/{len(rows)} ({count / len(rows):.1%})")


if __name__ == "__main__":
    main()
