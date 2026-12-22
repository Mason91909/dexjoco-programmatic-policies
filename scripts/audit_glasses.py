"""Audit native fold_glasses events on 40 fresh seeds.

Run python -m scripts.audit_glasses from the repository root with the glasses
template prepared. All event steps are one-based, after the action. A joint
threshold crossing and a box entry may happen at different times. Native success
requires 50 consecutive samples with both hinges folded and the reference point
inside the box. The native predicate ignores the box's rotation and the spatial
extent of the glasses. No diagnostic values are sent to the controller.
"""

import argparse
import csv
import multiprocessing as mp
import os
import sys
from hashlib import sha256
from pathlib import Path

SEEDS = range(99700, 99740)
HOLD_STEPS = 50
LIMIT = 1200


def diagnose(samples):
    """Reconstruct the native counter and verify the first success and termination."""
    first = dict.fromkeys(("joint0", "joint1", "folded", "inside", "simultaneous"))
    streak = dict.fromkeys(first, 0)
    longest = dict.fromkeys(first, 0)
    hold_step = None
    for step, (j0, j1, relative, counter, success, terminated) in enumerate(samples, 1):
        x, y, z = relative
        folded = j0 > 1.1 and j1 > 1.1
        inside = -0.145 <= x <= 0.145 and -0.145 <= y <= 0.145 and -0.045 <= z <= 0.0475 - 0.02
        flags = (j0 > 1.1, j1 > 1.1, folded, inside, folded and inside)
        for key, active in zip(first, flags, strict=True):
            if active and first[key] is None:
                first[key] = step
            streak[key] = streak[key] + 1 if active else 0
            longest[key] = max(longest[key], streak[key])

        if streak["simultaneous"] != counter:
            raise RuntimeError(f"Native counter mismatch at step {step}")
        if streak["simultaneous"] == HOLD_STEPS:
            hold_step = step
        if success != (hold_step is not None):
            raise RuntimeError(f"Native success mismatch at step {step}")
        if terminated != (success or step == LIMIT) or (terminated and step != len(samples)):
            raise RuntimeError(f"Native termination mismatch at step {step}")

    return {
        **{f"{key}_ever": int(value is not None) for key, value in first.items()},
        **{f"{key}_first": value for key, value in first.items()},
        **{f"{key}_longest": value for key, value in longest.items()},
        "both_events_ever": int(first["inside"] is not None and first["folded"] is not None),
        "hold_first": hold_step,
        "native_reconstructed": int(hold_step is not None),
    }


def outcome(events, unstable):
    """Assign each episode to a single observed outcome, without assuming an order."""
    if unstable:
        return "unstable"
    if events["native_reconstructed"]:
        return "success"
    if events["simultaneous_ever"]:
        return "short_hold"
    if events["both_events_ever"]:
        return "different_times"
    if events["folded_ever"]:
        return "fold_only"
    if events["inside_ever"]:
        return "inside_only"
    return "neither"


def audit(seed):
    import cv2
    from dexjoco.tasks import CONFIG_MAPPING

    from zero_setup.controller import Controller, model_path
    from zero_setup.sim import TASKS, rollout

    cv2.setNumThreads(1)
    task = TASKS["glasses"]
    model = model_path("glasses")
    digest = sha256(model.read_bytes()).hexdigest()
    program = Controller("glasses")
    env = CONFIG_MAPPING[task.name]().get_environment(
        policy_mode=True,
        render_mode="rgb_array",
        randomize=True,
        randomize_dynamics=False,
        seed=seed,
    )
    samples = []
    native_step = env.step

    def observe(action):
        result = native_step(action)
        raw = env.unwrapped
        # Match the native axis-aligned test using model.body_pos. The native
        # scoring function mutates its counter, so never invoke it from here.
        box_id = raw._model.body("open_box").id
        relative = raw._data.sensor("glass_pos").data - raw._model.body_pos[box_id]
        j0 = float(raw._data.sensor("glass_joint_0_pos").data[0])
        j1 = float(raw._data.sensor("glass_joint_1_pos").data[0])
        samples.append(
            (
                j0,
                j1,
                relative,
                int(raw._success_trigger_count),
                bool(result[-1]["succeed"]),
                bool(result[2]),
            )
        )
        return result

    try:
        if env.unwrapped._success_trigger_target != HOLD_STEPS or task.limit != LIMIT:
            raise RuntimeError("The native hold target or episode horizon changed")
        env.step = observe
        row = rollout(env, task, program)
    finally:
        env.step = native_step
        env.close()

    events = diagnose(samples)
    if len(samples) != row["steps"] or (
        not row["unstable"]
        and (not samples[-1][-1] or events["native_reconstructed"] != row["success"])
    ):
        raise RuntimeError(f"Native scoring mismatch for seed {seed}")
    if sha256(model.read_bytes()).hexdigest() != digest:
        raise RuntimeError(f"Glasses template changed during seed {seed}")
    return {
        "seed": seed,
        "steps": row["steps"],
        "native": int(row["success"]),
        "unstable": int(row["unstable"]),
        "outcome": outcome(events, row["unstable"]),
        "controller_hold_first": None if row["held_from"] is None else row["held_from"] + 1,
        **events,
        "initial_state_sha256": row["initial_state_sha256"],
        "actions_sha256": row["actions_sha256"],
        "model_sha256": digest,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/glasses-audit.csv"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    rows = []
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for row in pool.imap(audit, SEEDS, chunksize=1):
            rows.append(row)
            print(f"{row['seed']}  {row['outcome']}  {row['steps']} steps", flush=True)
    if len({row["model_sha256"] for row in rows}) != 1:
        raise RuntimeError("Glasses template changed during the audit")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for key in (
        "joint0_ever",
        "joint1_ever",
        "folded_ever",
        "inside_ever",
        "both_events_ever",
        "simultaneous_ever",
        "native",
        "unstable",
    ):
        count = sum(row[key] for row in rows)
        print(f"{key}: {count}/{len(rows)} ({count / len(rows):.1%})")


if __name__ == "__main__":
    main()
