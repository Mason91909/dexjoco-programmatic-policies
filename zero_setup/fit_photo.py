"""Triangulate the camera grip and wall emblem from one bimanual demonstration."""

import numpy as np

from .photo import grip, logo, ray, triangulate

EPISODE = 25
REQUIRED_FRAMES = {
    "wrist_left": range(36, 61, 3),
    "wrist_right": (0, 10, 20, 30, 40, 130, 180, 200, 220, 250, 270),
}


def fit(action, state, frames, cal):
    body = triangulate(
        [ray(image, state[t, 7:14], cal, grip) for t, image in frames["wrist_left"].items()]
    )
    target = triangulate(
        [ray(image, state[t, :7], cal, logo) for t, image in frames["wrist_right"].items()]
    )
    if body is None or target is None:
        raise ValueError("Insufficient parallax for camera or emblem in demonstration")

    # Use the measured left wrist height to time the pickup and lift.
    grasp = np.argmin(state[: len(action) // 2, 9])
    lift = grasp + np.argmax(state[grasp:, 9])
    return {
        "episode": EPISODE,
        "action": action,
        "grasp": grasp,
        "lift": lift,
        "body": body,
        "target": target,
    }
