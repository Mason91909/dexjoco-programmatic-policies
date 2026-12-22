"""Retarget one tablet demonstration with two wrist-camera observations in sequence.

Observe the bezel during approach, then estimate the lifted keypad before tapping.
All metric scale comes from hand-eye calibration and observed wrist motion.
"""

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

GRASP_VIEWS = (12, 16, 20, 24, 28, 32, 36)
KEY_VIEWS = (150, 155, 160, 165, 170)
FRAMES = {
    **{i: ("wrist_left",) for i in GRASP_VIEWS},
    **{i: ("wrist_right",) for i in KEY_VIEWS},
}

# Six visible keys in order of image row in the reference approach. The two
# axes run from 1 towards 3 and 7. Unit length is one unknown key pitch.
GRID = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0], [0, 2, 0], [1, 1, 0], [2, 0, 0]], float)
TAP_INDICES = [0, 2, 5]


def corner(image):
    """Find the upper endpoint of the bright-to-dark inner bezel edge."""
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return None
    x, y, u, v = lines.reshape(-1, 4).T
    # Initial left wrist sees the near-vertical bezel in the lower right.
    valid = (
        (x > 0.49 * w)
        & (u > 0.49 * w)
        & (y - v > 0.11 * h)
        & (v > 0.30 * h)
        & (np.abs(x - u) < 0.25 * (y - v))
    )
    candidates = []
    for sx, sy, ex, ey in lines.reshape(-1, 4)[valid]:
        t = np.linspace(0.1, 0.8, 24)
        iy = np.round(ey + t * (sy - ey)).astype(int)
        ix = np.round(ex + t * (sx - ex)).astype(int)
        if ix.max() + 6 >= w:
            continue
        bright, dark = gray[iy, ix - 5], gray[iy, ix + 5]
        contrast = np.median((bright.astype(float) - dark) / (bright + 1.0))
        if contrast > 0.3:
            candidates.append((ex, ey))
    if not candidates:
        return None
    # Compression can split an edge. Use the uppermost segment in its cluster.
    rightmost = max(candidates)[0]
    cluster = [p for p in candidates if rightmost - p[0] < 0.025 * w]
    return np.array(min(cluster, key=lambda p: p[1]))


def camera(pose, cal):
    mount = Rotation.from_quat(np.roll(pose[3:7], -1)) * Rotation.from_euler("z", np.pi)
    cam = mount * Rotation.from_quat(np.roll(cal["camera_quat_wxyz"], -1))
    eye = pose[:3] + mount.apply(cal["camera_offset_m"])
    focal = 320 / np.tan(np.deg2rad(cal["fov_y_deg"] / 2))
    return eye, cam, focal


def ray(pose, uv, cal):
    eye, cam, focal = camera(pose, cal)
    x, y = (uv - cal["principal_px"]) / focal
    direction = cam.apply([x, -y, -1])
    return eye, direction / np.linalg.norm(direction)


def bezel_position(views, cal):
    """Fit a common point to rays from the moving left wrist, rejecting outliers."""
    mats, offsets = [], []
    for state, uv in views:
        if uv is None:
            continue
        eye, d = ray(state[7:14], uv, cal)
        mat = np.eye(3) - np.outer(d, d)
        mats.append(mat)
        offsets.append(mat @ eye)
    if len(mats) < 3:
        return None
    m, b = np.array(mats), np.array(offsets)

    def point(ids):
        return np.linalg.lstsq(m[ids].sum(0), b[ids].sum(0), rcond=None)[0]

    def residual(x):
        return np.linalg.norm(m @ x - b, axis=1)

    hypotheses = [point([i, j]) for i in range(len(m)) for j in range(i)]
    p = min(hypotheses, key=lambda x: np.median(residual(x)))
    keep = residual(p) < 0.003  # maximum ray disagreement in metres
    if keep.sum() < 3 or np.linalg.matrix_rank(m[keep].sum(0)) < 3:
        return None
    return point(keep)


def dots(frame):
    """Bright, approximately elliptical key contours under varying illumination."""
    gray = frame.max(2)
    cut = np.mean(np.quantile(gray, [0.1, 0.9]))
    gray = cv2.GaussianBlur(gray, (3, 3), 0.8)
    contours = cv2.findContours(
        (gray > cut).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    cells = []
    for c in contours:
        area = cv2.contourArea(c)
        if len(c) < 5 or area < 0.002 * gray.size:
            continue
        (x, y), (w, h), _ = cv2.fitEllipse(c)
        if w <= 0 or h > w * 3.25 or x < 0 or y < 0.25 * len(gray):
            continue
        if 0.85 < area / (np.pi * w * h * 0.25) < 1.2:
            cells.append([x, y])
    return np.array(sorted(cells, key=lambda p: p[1])).reshape(-1, 2)


def keypad(centers, state, cal, scale, reference=None):
    """Fit the six-key plane. Reject ambiguous assignments by reprojection."""
    if len(centers) < len(GRID):
        return None
    if reference is not None:
        cost = np.linalg.norm(reference[:, None, :] - centers, axis=2)
        _, indices = linear_sum_assignment(cost)
        centers = centers[indices]
    else:
        centers = centers[: len(GRID)]
    eye, cam, f = camera(state[:7], cal)
    u, v = cal["principal_px"]
    k = np.array([[f, 0, u], [0, f, v], [0, 0, 1.0]])
    grid = GRID * scale
    ok, rv, tv = cv2.solvePnP(grid, centers.copy(), k, None)
    if not ok or tv[2, 0] < 0:
        return None
    proj, _ = cv2.projectPoints(grid, rv, tv, k, None)
    rmse = np.sqrt(np.mean((proj.reshape(-1, 2) - centers) ** 2))
    if not np.isfinite(rmse) or rmse >= 1.5:
        return None
    # Convert the OpenCV camera axes to the hand-eye convention.
    cam = cam * Rotation.from_euler("x", np.pi)
    return eye + cam.apply(tv.ravel() + Rotation.from_rotvec(rv.ravel()).apply(grid))


def plan(obs, cal, model):
    cmd = model["demonstration"].copy()
    steps = np.arange(len(cmd))
    views = []
    prev = 0
    for t in GRASP_VIEWS:
        yield from cmd[prev:t]
        views.append((obs["state"].copy(), corner(obs["wrist_left"])))
        prev = t
    p = bezel_position(views, cal)
    if p is None:
        return  # controller holds the last target if the bezel was lost
    delta = np.clip(p - model["bezel"], -0.09, 0.09)
    # Approach in the observed tablet frame, then return to the demo's lift pose.
    w = np.interp(steps, [prev, prev + 3, 82, 140], [0, 1, 1, 0])
    cmd[:, 22:25] += w[:, None] * delta

    corrections = []
    for j, t in enumerate(KEY_VIEWS):
        yield from cmd[prev:t]
        points = keypad(
            dots(obs["wrist_right"]), obs["state"], cal, model["scale"], model["pixels"][j]
        )
        if points is not None:
            corrections.append(points - model["points"][j])
        prev = t
    if corrections:
        # The moving tablet can settle after observation. Apply damped translations
        # per key, retaining the demonstration's orientation and finger commands.
        shift = np.median(corrections[-3:], axis=0)[TAP_INDICES] * [0.25, 0.2, 0.68]
        if np.linalg.norm(shift, axis=1).max() < 0.12:
            for axis in range(3):
                cmd[:, axis] += np.interp(
                    steps, [prev, prev + 9, 209, 249, 289], np.r_[0, shift[0, axis], shift[:, axis]]
                )
    # Tap and release timing follows episode 1. Gains were selected on development
    # episodes. Depth offsets are fractions of the inferred key pitch.
    cmd[:, 2] += model["scale"] * np.interp(
        steps,
        [170, 195, 213, 222, 235, 245, 251, 262, 273, 280],
        [0, -0.18, -0.18, 0.06, 0.06, -0.05, -0.05, 0.08, 0.08, 0],
    )
    yield from cmd[prev:]
