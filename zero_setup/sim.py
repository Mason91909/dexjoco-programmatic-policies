"""Run a policy against native DexJoCo. All simulator access stays on this side."""

import math
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Task:
    name: str
    limit: int
    wrists: tuple[str, ...]


# Independently whitelist sensors. Never let a controller choose the state width.
_SINGLE = ("wrist",)
_DUAL = ("wrist_left", "wrist_right")
TASKS = {
    "mouse": Task("click_mouse", 1200, _SINGLE),
    "hammer": Task("hammer_nail", 1000, _SINGLE),
    "microwave": Task("bimanual_microwave_cook", 1100, _DUAL),
    "assembly": Task("bimanual_assembly", 1500, _DUAL),
}
MAIN_TASKS = tuple(TASKS)
EXTRA_TASKS = {
    "water": Task("water_plant", 1000, _SINGLE),
    "ipad": Task("bimanual_unlock_ipad", 1200, _DUAL),
    "bucket": Task("pick_bucket", 1200, _SINGLE),
    "glasses": Task("fold_glasses", 1200, _SINGLE),
    "tongs": Task("pinch_tongs", 1000, _SINGLE),
    "photo": Task("bimanual_photograph", 1000, _DUAL),
    "hanoi": Task("bimanual_hanoi", 1500, _DUAL),
}
TASKS.update(EXTRA_TASKS)
TIME_TOLERANCE_S = 1e-5


def environment_action(command, task):
    """Convert [xyz, rotation vector, fingers] per arm to DexJoCo's layout."""
    a = np.asarray(command, dtype=np.float64)
    if a.shape != (22 * len(task.wrists),) or not np.isfinite(a).all():
        raise ValueError("Expected a finite 22-D or 44-D policy command")
    poses, hands = [], []
    for arm in a.reshape(-1, 22):  # right, then left
        quat = Rotation.from_rotvec(arm[3:6]).as_quat(scalar_first=True)
        poses.extend([arm[:3], quat])
        hands.append(arm[6:])
    return np.concatenate(poses + hands)


def policy_inputs(obs, task, requested):
    """Accept only the two proprioceptive fields and the requested wrist RGB."""
    state = np.asarray(obs["state"], dtype=np.float64)
    if state.shape != (23 * len(task.wrists),) or not np.isfinite(state).all():
        raise ValueError("Unexpected DexJoCo proprioception, refusing to pass it through")
    if not set(requested).issubset(task.wrists):
        raise ValueError("Only wrist views are allowed")
    views = {}
    for name in requested:
        rgb = obs[name]
        if (
            not isinstance(rgb, np.ndarray)
            or rgb.dtype != np.uint8
            or rgb.shape != (640, 640, 3)
            or rgb.std() < 3
        ):
            raise ValueError(f"Missing or invalid RGB from {name}")
        views[name] = rgb.copy()
    return state.copy(), views


def _skip_render(*args, **kwargs):
    return None


def mouse_diagnostics(samples):
    """Post-action events, one-based. Step zero is up and off the pad.

    A complete click needs a new press on the pad and a later release of the
    same press, with both endpoints and all intervening samples on the pad.
    """
    pad, down = np.asarray(samples, dtype=bool).T
    was_pad = np.r_[False, pad[:-1]]
    was_down = np.r_[False, down[:-1]]
    rising = pad & down & ~was_down
    stable = rising & was_pad
    released = pad & was_pad & was_down & ~down

    def first(mask):
        return int(np.argmax(mask)) + 1 if mask.any() else None

    entry = first(pad & down)
    held = 0
    if entry is not None:
        i = entry - 2
        while i >= 0 and down[i]:
            held += 1
            i -= 1

    # Ignore releases of a button that was held down before entering the pad.
    waiting = False
    complete = None
    for i in range(len(samples)):
        if waiting and released[i]:
            complete = i + 1
            break
        waiting = stable[i] or (waiting and pad[i] and down[i])

    return {
        "mouse_on_pad_first": first(pad),
        "pressed_first": first(down),
        "pressed_on_pad_first": entry,
        "held_before_entry_press": held > 0,
        "held_steps_before_entry_press": held,
        "slid_in_pressed": held > 0 and not bool(pad[entry - 2]),
        "onpad_rising_edge": bool(rising.any()),
        "stable_pad_rising_edge": bool(stable.any()),
        "stable_press_first": first(stable),
        "release_on_pad": bool(released.any()),
        "ordered_click": complete is not None,
        "ordered_release_first": complete,
        "pressed_at_end": bool(down[-1]),
    }


def rollout(env, task, controller):
    """Execute one closed-loop episode. Caller owns the environment's lifetime."""
    # Crop by field name *before* flattening. Reject upstream layout drift at runtime.
    # In particular, several observation_space declarations report one finger joint
    # while actual observations contain sixteen.
    if tuple(env.proprio_keys[:2]) != ("tcp_pose", "gripper_pose"):
        raise ValueError("Unsupported DexJoCo observation layout")
    env.proprio_keys = ["tcp_pose", "gripper_pose"]
    raw = env.unwrapped
    raw.hz = 1e9  # skip wall-clock pacing only, keep the simulator's control timestep
    obs, _ = env.reset()
    dt = raw._model.opt.timestep * raw._n_substeps
    if not math.isfinite(dt) or dt <= 0:
        raise RuntimeError("Invalid simulator timestep")
    renderer = getattr(raw, "_mj_viewer", None) or raw._viewer
    render = renderer.render
    rgb = []
    commands = sha256()
    diagnostics = {"max_xyz_step_m": 0.0}
    last_xyz = None
    mouse_samples = []
    if task == TASKS["assembly"]:
        diagnostics["peg_bottom_contact_first"] = None
    try:
        for t in range(task.limit):
            robot, views = policy_inputs(obs, task, controller.needs())
            if t == 0:
                if set(views) != set(task.wrists):
                    raise ValueError("Controller must request the initial wrist views")
                initial = sha256(robot.astype("<f8", copy=False).tobytes()).hexdigest()
            for key, image in views.items():
                rgb.append([t, key, sha256(image.tobytes()).hexdigest()])

            command = controller.command(robot, views)
            action = environment_action(command, task)
            commands.update(np.asarray(command, dtype="<f8").tobytes())
            xyz = np.asarray(command).reshape(-1, 22)[:, :3].copy()
            if last_xyz is not None:
                distance = float(np.linalg.norm(xyz - last_xyz, axis=1).max())
                diagnostics["max_xyz_step_m"] = max(diagnostics["max_xyz_step_m"], distance)
            last_xyz = xyz

            # step() returns the *next* observation. Preserve DexJoCo's native
            # renderer (including camera order) on each requested timestep.
            renderer.render = render if controller.needs() else _skip_render
            obs, _, terminated, truncated, info = env.step(action)
            # Diagnostics are post-action and read-only. Never call methods that
            # update task counters, and never feed these values back to the policy.
            if task == TASKS["mouse"]:
                mouse_samples.append((bool(raw._mouse_in_mousepad()), bool(raw._detect_click())))
            if (
                task == TASKS["assembly"]
                and diagnostics["peg_bottom_contact_first"] is None
                and raw._success_counter > 0
            ):
                # Native assembly increments this counter only on peg–bottom contact.
                diagnostics["peg_bottom_contact_first"] = t + 1
            warnings = int(sum(raw._data.warning.number))
            error = abs(float(raw._data.time) - (t + 1) * dt)
            unstable = warnings > 0 or not math.isfinite(error) or error > TIME_TOLERANCE_S
            if unstable or terminated or truncated:
                if task == TASKS["mouse"]:
                    diagnostics.update(mouse_diagnostics(mouse_samples))
                return {
                    "success": bool(info["succeed"]) and not unstable,
                    "steps": t + 1,
                    "unstable": unstable,
                    "warnings": warnings,
                    "time_error_s": error if math.isfinite(error) else None,
                    "held_from": controller.held_from,
                    "initial_state_sha256": initial,
                    "actions_sha256": commands.hexdigest(),
                    "rgb": rgb,
                    "diagnostics": diagnostics,
                }
        raise RuntimeError(f"{task.name} exceeded its native step limit without terminating")
    finally:
        renderer.render = render


def evaluate_episode(key, seed, mouse_mode="push", *, model=None, replay=False):
    """Use the benchmark's rand_full setting, with dynamics randomization disabled."""
    import cv2
    from dexjoco.tasks import CONFIG_MAPPING

    from .controller import Controller

    cv2.setNumThreads(1)
    task = TASKS[key]
    controller = Controller(key, mouse_mode=mouse_mode, model=model, replay=replay)
    env = CONFIG_MAPPING[task.name]().get_environment(
        policy_mode=True,
        render_mode="rgb_array",
        randomize=True,
        randomize_dynamics=False,
        seed=seed,
    )
    try:
        return rollout(env, task, controller)
    finally:
        env.close()
