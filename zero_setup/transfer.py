"""Register a demonstration to a visible landmark with calibrated wrist motion."""

import numpy as np
from scipy.spatial.transform import Rotation

from .assembly import View, edge_ratio, ramp, triangulate


def _landmark(view, detect):
    """An image detector supplies one pixel center and optionally a horizontal edge."""
    result = detect(view.rgb)
    if result is None:
        return None
    center, edge = result
    yaw = 0.0
    if edge is not None:
        direction = np.diff(view.ratio(edge), axis=0)[0]
        yaw = np.arctan2(direction[1], direction[0])
    return view.eye, view.ratio(center), yaw


def _reference_height(points):
    # Recover a landmark's height from multiple rays. No known scene lengths.
    origins, slopes, _ = zip(*points)
    slopes = np.asarray(slopes)
    intercepts = (
        np.array([p[:2] for p in origins]) + slopes * np.array([p[2] for p in origins])[:, None]
    )
    spread = slopes - np.mean(slopes, axis=0)
    if np.square(spread).sum() < 1e-4:
        raise ValueError("Insufficient motion for estimating the reference depth")
    return (spread * (intercepts - intercepts.mean(axis=0))).sum() / np.square(spread).sum()


def _pose(points, height):
    xy = [origin[:2] + slope * (origin[2] - height) for origin, slope, _ in points]
    angles = np.array([angle for _, _, angle in points])
    return np.r_[np.median(xy, axis=0), height, np.angle(np.mean(np.exp(1j * angles)))]


def build(state, frames, cal, steps, detector):
    """Fit table and target from a single demonstration's approach segment."""
    dual = "wrist_right" in frames
    view = frames["wrist_right" if dual else "wrist"]

    def camera(t):
        return View(view[t], state[t, :7], cal)

    edge_x, surface = triangulate([camera(i) for i in (0, 4, 8, 12, 16)])
    points = [_landmark(camera(t), detector) for t in steps]
    valid = [p for p in points if p is not None]
    if len(valid) < 3:
        raise ValueError("Not enough landmark detections in the demonstration")
    target = _pose(valid, _reference_height(valid))
    return {
        "surface": surface,
        "edge_x": edge_x,
        "target": target,
    }


def table_change(first, model):
    """Convert the shift of the far table edge into a vertical offset."""
    g = edge_ratio(first)
    if abs(g) < 1e-4:
        return 0.0
    shift = first.eye[2] - (model["edge_x"] - first.eye[0]) / g - model["surface"]
    return float(np.clip(shift, -0.08, 0.08))


def align(obs, cal, model, steps, detector, *, fade=None, feedback=False):
    """Correct only TCP poses. Both comparisons use identical recorded finger commands."""
    seq = model["demonstration"]
    key = "wrist_right" if seq.shape[1] == 44 else "wrist"

    def camera():
        return View(obs[key], obs["state"][:7], cal)

    dz = table_change(camera(), model)
    points = []
    start = 0
    for t in steps:
        yield from seq[start:t]
        point = _landmark(camera(), detector)
        if point is not None:
            points.append(point)
        start = t
    ref = model["target"]
    delta = np.zeros(2)
    yaw = 0.0
    if len(points) >= 2:
        actual = _pose(points, ref[2] + dz)
        delta = np.clip(actual[:2] - ref[:2], -0.1, 0.1)
        yaw = np.clip(np.angle(np.exp(1j * (actual[3] - ref[3]))), -0.45, 0.45)
    cmd = seq[start:].copy()
    t = np.arange(start, len(seq))
    rise = ramp((t - start + 1) / 16)
    w = rise if fade is None else rise * (1 - ramp((t - fade[0]) / max(1, fade[1] - fade[0])))
    turn = Rotation.from_rotvec(np.outer(w, [0, 0, yaw]))
    for j in range(0, cmd.shape[1], 22):
        xyz = cmd[:, j : j + 3]
        xyz[:] = ref[:3] + turn.apply(xyz - ref[:3])
        xyz[:, :2] += w[:, None] * delta
        xyz[:, 2] += rise * dz
        if yaw:
            rot = cmd[:, j + 3 : j + 6]
            rot[:] = (turn * Rotation.from_rotvec(rot)).as_rotvec()
    # The measured wrist can lag a command substantially. Follow the recorded
    # wrist path shifted by the same translation as the current command.
    for i, target in enumerate(cmd, start):
        if feedback:
            for arm in range(cmd.shape[1] // 22):
                xyz = slice(22 * arm, 22 * arm + 3)
                tcp = slice(7 * arm, 7 * arm + 3)
                offset = target[xyz] - seq[i, xyz]
                error = model["wrist_xyz"][i, arm] + offset - obs["state"][tcp]
                target[xyz] += 0.45 * np.clip(error, -0.03, 0.03)
        yield target
