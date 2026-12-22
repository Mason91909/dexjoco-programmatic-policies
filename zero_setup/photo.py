"""Align a bimanual photograph to the camera grip and a visible wall emblem."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .controller import hold

FRAMES = {t: ("wrist_left",) for t in (20, 30, 40, 50, 55, 60, 65)}


def grip(image):
    """Locate the dark rectangular inset in the pale camera grip."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    rows, cols = gray.shape
    for level in (50, 40, 32, 65):
        mask = (gray < level).astype(np.uint8)
        # A dark tabletop can enclose the entire grip. Keep foreground islands
        # at any nesting depth and reject the holes around them.
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if hierarchy[0][i, 3] >= 0 or not 160 <= area <= 18000:
                continue
            (u, v), (w, h), angle = cv2.minAreaRect(contour)
            if not (0 <= u < cols and 0 <= v < rows) or gray[int(v), int(u)] >= level:
                continue
            if w < h:
                w, h = h, w
                angle += 90
            angle %= 180
            if contour[:, :, 0].max() > cols - 4 or contour[:, :, 1].max() > rows - 4:
                continue
            # The chosen wrist path keeps the grip below the horizon.
            if not (v > 250 and u > 150 and 1.2 < w / h < 4.2 and 19 < angle < 140):
                continue
            if area / (w * h) > 0.65 and (best is None or area > best[0]):
                best = area, np.array([u, v])
        if best is not None:
            return best[1]
    return None


def logo(image):
    """Find the circular red dot printed on the target."""
    r, g, b = cv2.split(image.astype(np.float32))
    mask = (r > 65) & (g < r * 0.43) & (b < r * 0.5)
    contours = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[
        0
    ]
    candidates = []
    for contour in contours:
        (x, y), radius = cv2.minEnclosingCircle(contour)
        area = cv2.contourArea(contour)
        if area >= 30 and area / np.pi / radius / radius >= 0.5:
            candidates.append([area, x, y])
    return np.array(max(candidates)[1:]) if candidates else None


def ray(image, q, cal, detect):
    """Return the projection equations perpendicular to a measured viewing ray."""
    uv = detect(image)
    if uv is None:
        return None
    mount = Rotation.from_quat(q[3:7], scalar_first=True) * Rotation.from_euler("z", np.pi)
    cam = mount * Rotation.from_quat(cal["camera_quat_wxyz"], scalar_first=True)
    eye = q[:3] + mount.apply(cal["camera_offset_m"])
    focal = 320 / np.tan(np.deg2rad(cal["fov_y_deg"] / 2))
    direction = cam.as_matrix() @ np.r_[(uv - cal["principal_px"]) / [focal, -focal], -1]
    proj = np.eye(3) - np.outer(direction, direction) / (direction @ direction)
    return proj, proj @ eye


def triangulate(rays):
    """Select a consensus of viewing rays and refit their least-squares intersection."""
    good = [item for item in rays if item is not None]
    if len(good) < 3:
        return None
    a, b = map(np.array, zip(*good))
    candidates = []
    for j in range(1, len(a)):
        for i in range(j):
            point = np.linalg.lstsq(a[i] + a[j], b[i] + b[j], rcond=None)[0]
            errors = np.linalg.norm(a @ point - b, axis=1)
            keep = errors < 0.005
            candidates.append((keep.sum(), -np.median(errors), keep))
    count, _, keep = max(candidates, key=lambda item: item[:2])
    if count < 3:
        return None
    point, _, rank, _ = np.linalg.lstsq(a[keep].sum(0), b[keep].sum(0), rcond=None)
    return point if rank == 3 else None


def adjusted(model, grab, aim):
    """Align the left grasp first, then move both hands together after lifting."""
    cmd = model["action"].copy()
    t = np.arange(len(cmd))
    grasp, lift = model["grasp"], model["lift"]
    pickup = np.interp(t, [0, 25, grasp + 9, lift - 5], [0, 1, 1, 0])
    transfer = np.interp(t, [lift, lift + 45], [0, 1])
    # A partial translation limits excursions while retaining the demonstrated
    # inter-hand geometry for the right finger's shutter press.
    aim = aim * 0.75
    cmd[:, 22:25] += pickup[:, None] * grab + transfer[:, None] * aim
    cmd[:, :3] += transfer[:, None] * aim
    return cmd


def plan(obs, cal, model):
    # Scan from two lateral offsets at the initial wrist height. Return to the
    # starting pose and let the arm settle before starting the grasp.
    base = hold(obs["state"])
    body, target = [], []
    for i in range(210):
        a = base.copy()
        a[22] += np.interp(i, [0, 12, 65, 95], [0, -0.10, -0.10, 0])
        a[23] += np.interp(i, [0, 12, 35, 47, 65, 95], [0, -0.18, -0.18, -0.40, -0.40, 0])
        yield a
        if i + 1 in FRAMES:
            image, q = obs["wrist_left"], obs["state"][7:14]
            body.append(ray(image, q, cal, grip))
            target.append(ray(image, q, cal, logo))

    camera, emblem = triangulate(body), triangulate(target)
    if camera is None or emblem is None:
        return
    yield from adjusted(model, camera - model["body"], emblem - model["target"])
