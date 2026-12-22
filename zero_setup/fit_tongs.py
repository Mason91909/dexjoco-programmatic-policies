"""Extract a reference pivot from wrist images in one tongs demonstration."""

import numpy as np

from .tongs import STEPS, observe, triangulate

EPISODE = 0
REQUIRED_FRAMES = {"wrist": STEPS}


def fit(action, state, frames, cal):
    rays = [observe(state[i], frames["wrist"][i], cal) for i in STEPS]
    pivot = triangulate(rays)
    if pivot is None:
        raise ValueError("Cannot triangulate the demonstration pivot")
    grasp = np.argmin(state[: len(action) // 2, 2])
    return {
        "episode": EPISODE,
        "action": action,
        "pivot": pivot,
        "wrist_xyz": state[: grasp + 12, :3],
        "grasp": grasp,
    }
