"""Identify the grasp interval and label geometry in the selected demonstration."""

import numpy as np

from .bucket import STEPS, label
from .transfer import build

EPISODE = 22
REQUIRED_FRAMES = {"wrist": (0, 4, 8, 12, 16, *STEPS)}


def fit(action, state, frames, cal):
    model = build(state, frames, cal, STEPS, label)
    grasp = np.argmin(state[: len(state) // 2, 2])
    model["fade"] = np.array([grasp + 26, grasp + 75])
    model["wrist_xyz"] = state[:, None, :3]
    return model
