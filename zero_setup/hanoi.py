"""Estimate a common shift of the three posts from the stationary blue disk."""

import cv2
import numpy as np

from .transfer import align

STEPS = (0, 12, 20, 28, 36, 44)
FRAMES = {t: ("wrist_right",) for t in STEPS if t}


def disk(rgb):
    r, g, b = cv2.split(rgb.astype(np.float32))
    mask = (b > 1.44 * np.maximum(r, g) + 17).astype(np.uint8)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    if min(x, y, 640 - x - w, 640 - y - h) < 2 or cv2.contourArea(c) < 800:
        return None
    m = cv2.moments(cv2.convexHull(c))
    return np.array([m["m10"], m["m01"]]) / m["m00"], None


def plan(obs, cal, model):
    yield from align(obs, cal, model, STEPS, disk, feedback=True)
