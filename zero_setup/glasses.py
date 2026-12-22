"""Align the visible right lens before folding. Release the correction en route to the case."""

import cv2
import numpy as np

from .transfer import align

STEPS = (26, 29, 32, 35, 38, 41)
FRAMES = {t: ("wrist",) for t in STEPS}


def lens(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    for level in (46, 34, 58, 26):
        dark = (gray < level).astype(np.uint8)
        contours, tree = cv2.findContours(dark, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        candidates = []
        for j, c in enumerate(contours):
            x, y, w, h = cv2.boundingRect(c)
            if tree[0, j, 3] < 0 or w < 100 or y < rgb.shape[0] * 0.38 or not 1.05 < w / h < 2.6:
                continue
            m = cv2.moments(c)
            if not 0.50 * w * h < m["m00"] < 0.96 * w * h:
                continue
            center = np.array([m["m10"], m["m01"]]) / m["m00"]
            if center[0] < 0.32 * rgb.shape[1]:
                continue
            u, v = c[:, 0].T
            cols = np.arange(x + w // 5, x + 4 * w // 5)
            values = np.full(w, gray.shape[0])
            np.minimum.at(values, u - x, v)
            line = np.polyfit(cols, values[cols - x], 1)
            edge = np.c_[cols[[0, -1]], np.polyval(line, cols[[0, -1]])]
            candidates.append((center, edge))
        if candidates:
            return max(candidates, key=lambda a: a[0][0])
    return None


def plan(obs, cal, model):
    yield from align(obs, cal, model, STEPS, lens, fade=model["fade"])
