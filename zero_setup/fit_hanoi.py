"""Measure the blue disk position from right-wrist demonstration parallax."""

import numpy as np

from .hanoi import STEPS, disk
from .transfer import build

EPISODE = 14
REQUIRED_FRAMES = {"wrist_left": (0,), "wrist_right": tuple(sorted({0, 4, 8, 12, 16, *STEPS}))}


def fit(action, state, frames, cal):
    model = build(state, frames, cal, STEPS, disk)
    model["wrist_xyz"] = np.stack([state[:, :3], state[:, 7:10]], axis=1)
    return model
