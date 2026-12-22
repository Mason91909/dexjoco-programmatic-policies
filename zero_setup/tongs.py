"""Register a visible pivot before grasping and replay the finger motion."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

# Observe from distinct wrist poses on the way in, before touching the handles.
STEPS = (12, 18, 24, 30, 36, 42)
FRAMES = {i: ("wrist",) for i in STEPS}


def pivot(image):
    """Find a dark elliptical pin just to the left of the red handles."""
    r, g, b = cv2.split(image)
    red = r.astype(float) > 2 * np.maximum(g, b).astype(float) + 16
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.6)
    h, w = gray.shape
    centers = []
    # A range of cutoffs handles different illumination and MP4 quantization.
    for cutoff in range(6, 72, 4):
        mask = cv2.inRange(gray, 0, cutoff)
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for c in contours:
            if len(c) < 20 or len(c) > 180:
                continue
            area = cv2.contourArea(c)
            if area < 60 or area > 1500:
                continue
            (x, y), (small, large), _ = cv2.fitEllipse(c)
            if not (0 < small <= large and small >= 0.42 * large):
                continue
            if not (large / 2 < x < w - large / 2 and 0.36 * h < y < h - large / 2):
                continue
            if abs(area / (small * large * np.pi / 4) - 1) > 0.08:
                continue
            if area < 0.88 * cv2.contourArea(cv2.convexHull(c)):
                continue
            # Reject holes in a mask and blobs with no adjacent handle.
            if gray[round(y), round(x)] > cutoff:
                continue
            d = round(2 * large)
            region = red[round(y) - d : round(y) + d, round(x) : round(x) + 2 * d]
            if region.sum() > area * 0.5:
                centers.append([x, y])
    if len(centers) < 2:
        return None
    centers = np.asarray(centers)
    nearby = np.linalg.norm(centers[:, None] - centers, axis=2) < 2
    cluster = nearby[nearby.sum(axis=1).argmax()]
    if cluster.sum() < 2:
        return None
    return np.median(centers[cluster], axis=0)


def observe(state, image, cal):
    """Convert the detected pixel to a ray from the measured camera pose."""
    pixel = pivot(image)
    if pixel is None:
        return None
    mount = Rotation.from_quat(state[3:7], scalar_first=True) * Rotation.from_euler("z", np.pi)
    origin = state[:3] + mount.apply(cal["camera_offset_m"])
    view = mount * Rotation.from_quat(cal["camera_quat_wxyz"], scalar_first=True)
    focal = image.shape[0] / (2 * np.tan(np.deg2rad(cal["fov_y_deg"]) / 2))
    x, y = (pixel - cal["principal_px"]) / focal
    direction = view.apply([x, -y, -1.0])
    return origin, direction / np.linalg.norm(direction)


def triangulate(rays):
    """Least-squares ray intersection, discarding inconsistent views."""
    valid = [ray for ray in rays if ray is not None]
    if len(valid) < 3:
        return None
    origins, dirs = (np.stack(v) for v in zip(*valid))
    projectors = np.eye(3) - dirs[:, :, None] * dirs[:, None, :]
    rhs = np.einsum("ijk,ik->ij", projectors, origins)
    keep = np.ones(len(valid), dtype=bool)
    while keep.sum() >= 3:
        normal = projectors[keep].sum(axis=0)
        if np.linalg.cond(normal) > 1000:
            return None
        point = np.linalg.solve(normal, rhs[keep].sum(axis=0))
        errors = np.linalg.norm(projectors @ point - rhs, axis=1)
        worst = np.where(keep, errors, -1).argmax()
        if errors[worst] < 0.003:
            if np.all(((point - origins[keep]) * dirs[keep]).sum(axis=1) > 0):
                return point
            return None
        keep[worst] = False
    return None


def plan(obs, cal, model):
    """Only the wrist translation changes. The pinches follow the human timing."""
    commands = model["action"]
    rays = []
    start = 0
    for step in STEPS:
        yield from commands[start:step]
        rays.append(observe(obs["state"], obs["wrist"], cal))
        start = step
    point = triangulate(rays)
    if point is None:
        return
    shift = point - model["pivot"]
    if np.linalg.norm(shift) > 0.12:
        return
    rest = commands[start:].copy()
    phase = np.minimum(1.0, (np.arange(len(rest)) + 1) / 18)
    rest[:, :3] += (phase**2 * (3 - 2 * phase))[:, None] * shift
    # The arm lags its target. During approach, also match the demonstrated
    # measured wrist path, translated by the same amount as the commands.
    # Fade this correction during lift. Keep the original rotation and hand.
    grasp = int(model["grasp"])
    for i, command in enumerate(rest, start):
        weight = np.clip((grasp + 12 - i) / 10, 0.0, 1.0)
        if weight > 0:
            delta = command[:3] - commands[i, :3]
            error = model["wrist_xyz"][i] + delta - obs["state"][:3]
            command[:3] += 1.5 * weight * np.clip(error, -0.04, 0.04)
        yield command
