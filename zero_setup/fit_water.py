"""Recover a spray-bottle reference and motion timing from one wrist demonstration."""

import numpy as np

from .water import FRAMES, corner_rays, illumination, locate

# First episode at the median length of the rand_full water demonstrations.
EPISODE = 3
REQUIRED_FRAMES = {"wrist": (0, *FRAMES)}


def fit(action, state, frames, cal):
    images = frames["wrist"]
    light = illumination(images[0])
    reference = locate([corner_rays(state[t], images[t], cal, light) for t in FRAMES])
    if reference is None or reference[3] <= 0:
        raise ValueError("Insufficient parallax for the demonstrated bottle grasp")

    # Infer the grasp and the end of the lift from measured wrist height.
    grasp = np.argmin(state[: len(action) // 2, 2])
    aim = grasp + np.argmax(state[grasp:, 2])
    return {
        "episode": EPISODE,
        "action": action,
        "reference": reference,
        "grasp": grasp,
        "aim": aim,
    }
