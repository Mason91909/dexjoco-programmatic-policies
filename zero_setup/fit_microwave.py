"""Recover relative image references from a single bimanual demonstration."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

EPISODE = 32
REQUIRED_FRAMES = {"wrist_left": range(32), "wrist_right": range(80)}


def handeye(pose, cal):
    mount = R.from_quat(np.roll(pose[3:7], -1)) * R.from_euler("z", np.pi)
    camera = mount * R.from_quat(np.roll(cal["camera_quat_wxyz"], -1))
    eye = pose[:3] + mount.apply(cal["camera_offset_m"])
    f = 320 / np.tan(np.deg2rad(cal["fov_y_deg"] / 2))
    return eye, camera, f


def ray(pose, uv, cal):
    eye, rot, f = handeye(pose, cal)
    x, y = (np.array(uv) - cal["principal_px"]) / f
    return eye, rot.apply([x, -y, -1])


def red_mask(im):
    # Segment the largest connected red component with Otsu thresholding.
    r, g, _b = cv2.split(im.astype("float32"))
    contrast = np.clip((r - g) / (r + g + 12) * 255, 0, 255).astype("uint8")
    _, mask = cv2.threshold(contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    i = 1 + np.argmax(stats[1:, 4])
    return labels == i, stats[i], centroids[i]


def triangulate(right, state, cal):
    # Intersect the rays to the red centroid as the right wrist approaches.
    rays = []
    for i, frame in enumerate(right):
        _mask, (x, y, w, h, _area), uv = red_mask(frame)
        if min(x, y, frame.shape[1] - x - w, frame.shape[0] - y - h) <= 1:
            continue
        eye, direction = ray(state[i, :7], uv, cal)
        n = direction / np.linalg.norm(direction)
        proj = np.eye(3) - np.outer(n, n)
        rays.append((proj, proj @ eye))
    A, b = map(np.array, zip(*rays))
    use = np.ones(len(A), bool)
    for _ in range(4):
        point = np.linalg.solve(A[use].sum(0), b[use].sum(0))
        err = np.linalg.norm(A @ point - b, axis=1)
        use = err <= np.quantile(err, 0.8)
    return point


def edge_height(left, state, cal):
    # Recover depth from a bright horizontal edge and left wrist parallax.
    im = left.astype(np.float32).mean(axis=-1)
    dif = np.maximum(np.diff(im, axis=1), 0)
    dif *= np.hanning(dif.shape[1])[None, :, None]
    j = np.argmax(dif[0].sum(axis=1))
    weights = dif[0, j]
    u = np.average(np.arange(len(weights)), weights=weights)
    v = j + 0.5
    eye, direction = ray(state[0, 7:14], (u, v), cal)
    # Use the range of left wrist travel to bound the depth search.
    span = np.ptp(state[:, 7:10], axis=0).max()
    dist = np.linspace(span / 10, 3 * span, 600)
    p = eye + dist[:, None] * direction
    score = np.zeros(len(dist))
    for i, frame in enumerate(im[1:], 1):
        origin, rot, f = handeye(state[i, 7:14], cal)
        q = (p - origin) @ rot.as_matrix()
        d = rot.inv().apply([0, 1, 0])
        line = np.cross(q, d)
        cols = np.arange(0, frame.shape[1], 4)
        u0, v0 = cal["principal_px"]
        rows = v0 + (line[:, 0, None] * (cols - u0) - f * line[:, 2, None]) / line[:, 1, None]
        ys = rows.astype(np.float32)
        xs = np.broadcast_to(cols, ys.shape).astype(np.float32)
        gradient = cv2.GaussianBlur(np.maximum(np.diff(frame, axis=0), 0), (3, 9), 1.5)
        scores = cv2.remap(gradient, xs, ys - 0.5, cv2.INTER_LINEAR).sum(axis=1)
        score += scores / (scores.max() + 1e-6)
    depth = dist[np.argmax(score)]
    # Convert pixel displacement to a local vertical displacement in meters.
    _, rot, f = handeye(state[0, 7:14], cal)
    dz = rot.inv().apply([0, 0, 1])
    slope = depth / (-f * dz[1] + (v - cal["principal_px"][1]) * dz[2])
    return slope


def fit(action, state, frames, cal):
    def stack(key):
        return np.stack([frames[key][i] for i in REQUIRED_FRAMES[key]])

    left, right = stack("wrist_left"), stack("wrist_right")
    center = triangulate(right, state, cal)
    slope = edge_height(left, state, cal)
    grasp = np.argmin(state[: int(0.75 * len(state)), 2])
    return {
        "episode": EPISODE,
        "action": action,
        "grasp": grasp,
        "center": center,
        "slope": slope,
        "left": left[0],
        "right": right[55],
        "pose": state[55, :7],
        "mask": red_mask(right[55])[0],
    }
