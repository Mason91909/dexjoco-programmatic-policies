"""Translate the demonstrated bottle grasp using parallax during the approach."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

FRAMES = {t: ("wrist",) for t in range(24, 46, 3)}
MIN_VIEWS = 5


def illumination(image):
    """Estimate the light color from the upper background in the reset view."""
    h, w = image.shape[:2]
    background = image[h // 6 : h // 3, w // 3 : 2 * w // 3]
    return np.maximum(np.median(background, axis=(0, 1)), 1).astype(np.float32)


def corners(image, light, ceiling):
    """Find the endpoints of the short top edge nearest the spray head."""
    r, g, b = cv2.split(image.astype(np.float32) / light)
    mask = (r > 1.8 * g) & (r > 1.4 * b) & (r > 0.22) & (r < ceiling) & (b > 0.15 * r)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 500:
        return None

    # In the demonstrated approach these corners are the upper and left extremes.
    # Tilt the two search directions slightly to separate near-vertical edges.
    hull = cv2.convexHull(contour).reshape(-1, 2)
    points = hull[np.argmin(hull @ np.array([[0.2, 1], [1, 0.25]]), axis=0)]
    if np.linalg.norm(points[0] - points[1]) < 5:
        return None
    return points


def corner_rays(q, image, cal, light, ceiling=1.65):
    """Express the XY intersections of two rays with a plane at unknown height h."""
    pts = corners(image, light, ceiling)
    if pts is None:
        return None
    mount = Rotation.from_quat(q[3:7], scalar_first=True) * Rotation.from_euler("z", np.pi)
    cam = mount * Rotation.from_quat(cal["camera_quat_wxyz"], scalar_first=True)
    eye = q[:3] + mount.apply(cal["camera_offset_m"])
    focal = 320 / np.tan(np.deg2rad(cal["fov_y_deg"] / 2))
    rays = cam.apply(np.c_[(pts - cal["principal_px"]) / [focal, -focal], -np.ones(2)])
    if np.any(rays[:, 2] >= -1e-6):
        return None
    ratio = rays[:, :2] / rays[:, 2:]
    return eye[:2] - eye[2] * ratio, ratio


def locate(observations):
    """Return the edge midpoint XYZ and length inferred from the wrist motion."""
    good = [item for item in observations if item is not None]
    if len(good) < MIN_VIEWS:
        return None

    # Each view predicts two corner locations XY(h) = a + b*h. Choose a
    # height from each view pair, skipping pairs with too little parallax.
    a, b = map(np.array, zip(*good))
    hypotheses = []
    for j in range(1, len(a)):
        for i in range(j):
            d = b[i] - b[j]
            if np.sum(d * d) < 0.02:
                continue
            h = np.sum(d * (a[j] - a[i])) / np.sum(d * d)
            xy = a + b * h
            errors = np.linalg.norm(xy - (xy[i] + xy[j]) / 2, axis=(1, 2))
            keep = errors < 0.006  # 6 mm tolerance across the two corner residuals
            hypotheses.append((keep.sum(), -np.median(errors), keep))
    if not hypotheses:
        return None
    n, _, keep = max(hypotheses, key=lambda item: item[:2])
    if n < MIN_VIEWS:
        return None

    # Refit one shared height by minimizing the scatter of each corner over views.
    a, b = a[keep], b[keep]
    d = b - b.mean(0)
    if np.sum(d * d) < 1e-10:
        return None
    h = -np.sum((a - a.mean(0)) * d) / np.sum(d * d)
    points = (a + b * h).mean(0)
    return np.r_[points.mean(0), h, np.linalg.norm(points[1] - points[0])]


def shifted(model, target):
    """Fade the horizontal pickup offset during transport and retain the height shift."""
    cmd = model["action"].copy()
    t = np.arange(len(cmd))
    start = max(FRAMES)
    weight = np.interp(t, [start, start + 8, model["grasp"] + 15, model["aim"]], [0, 1, 1, 0])
    offset = target[:3] - model["reference"][:3]
    cmd[:, :2] += weight[:, None] * offset[:2]
    cmd[:, 2] += np.clip((t - start) / 8, 0, 1) * offset[2]
    return cmd


def plan(obs, cal, model):
    light = illumination(obs["wrist"])
    samples = []
    prev = 0
    for t in FRAMES:
        yield from model["action"][prev:t]
        samples.append((obs["state"], obs["wrist"]))
        prev = t

    # Retry with a darker mask when red table texture merges into the bottle.
    # The only size check compares the estimated edge to the demonstration.
    for ceiling in (1.65, 0.75):
        rays = [corner_rays(q, rgb, cal, light, ceiling) for q, rgb in samples]
        target = locate(rays)
        if target is not None and abs(target[3] / model["reference"][3] - 1) < 0.10:
            yield from shifted(model, target)[prev:]
            return
