"""Build peg and socket templates directly from one bimanual demonstration."""

import numpy as np

from .assembly import reference

EPISODE = 62
STEPS = (0, 10, 20, 30, 40, 50)
REQUIRED_FRAMES = {"wrist_left": STEPS, "wrist_right": STEPS}


def fit(action, state, frames, cal):
    demo = {
        "episode": EPISODE,
        "cmd": action,
        "pose": state[list(STEPS), :14],
        "grasp": np.argmin(state[:, [2, 9]], axis=0),
    }
    for side in ("left", "right"):
        for t in STEPS:
            demo[f"{side}_{t}"] = frames[f"wrist_{side}"][t]
    return reference(demo, cal)
