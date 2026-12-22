"""Estimate the boxed food's displacement from its red-bordered label."""

import cv2
import numpy as np

from .transfer import align

STEPS = (28, 31, 34, 37, 40, 43)
FRAMES = {t: ("wrist",) for t in STEPS}


def label(rgb):
    r, g, b = cv2.split(rgb.astype(np.float32))
    red = ((r > 1.45 * g + 10) & (r > 1.22 * b + 10)).astype(np.uint8)
    mask = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    labels = []
    for j, c in enumerate(contours):
        _, _, w, h = cv2.boundingRect(c)
        if (
            tree[0, j, 3] < 0
            or w < 70
            or w < 1.2 * h
            or h < 16
            or cv2.contourArea(c) < 0.38 * w * h
        ):
            continue
        m = cv2.moments(c)
        center = np.array([m["m10"], m["m01"]]) / m["m00"]
        labels.append((center, None))
    return min(labels, key=lambda item: item[0][1]) if labels else None


def plan(obs, cal, model):
    yield from align(obs, cal, model, STEPS, label, fade=model["fade"], feedback=True)
