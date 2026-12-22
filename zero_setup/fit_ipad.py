"""Infer tablet scale and image references from the shortest public demonstration."""

import numpy as np
from scipy.spatial.transform import Rotation

from .ipad import GRASP_VIEWS, GRID, KEY_VIEWS, bezel_position, corner, dots, keypad, ray

EPISODE = 1
REQUIRED_FRAMES = {"wrist_left": GRASP_VIEWS, "wrist_right": KEY_VIEWS}


def key_pitch(state, pixels, cal):
    """Triangulate in the carrying wrist frame to compensate for tablet motion."""
    keys = []
    for j in range(len(GRID)):
        a, b = [], []
        for t, centers in zip(KEY_VIEWS, pixels, strict=True):
            eye, n = ray(state[t, :7], centers[j], cal)
            wrist = Rotation.from_quat(np.roll(state[t, 10:14], -1)).inv()
            eye = wrist.apply(eye - state[t, 7:10])
            n = wrist.apply(n)
            mat = np.eye(3) - np.outer(n, n)
            a.append(mat)
            b.append(mat @ eye)
        p, _, rank, _ = np.linalg.lstsq(np.vstack(a), np.concatenate(b), rcond=None)
        if rank < 3:
            raise ValueError("Insufficient wrist motion for keypad triangulation")
        keys.append(p)
    keys = np.array(keys)
    # Adjacent grid positions are one nominal pitch apart.
    pairs = np.argwhere(np.triu(np.linalg.norm(GRID[:, None] - GRID, axis=2) == 1))
    pitch = np.median(np.linalg.norm(keys[pairs[:, 0]] - keys[pairs[:, 1]], axis=1))
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("Invalid estimated key pitch")
    return pitch


def fit(action, state, frames, cal):
    views = [(state[t], corner(frames["wrist_left"][t])) for t in GRASP_VIEWS]
    bezel = bezel_position(views, cal)
    if bezel is None:
        raise ValueError("Insufficient left wrist views of the bezel")
    pixels = [dots(frames["wrist_right"][t])[: len(GRID)] for t in KEY_VIEWS]
    if any(len(view) < len(GRID) for view in pixels):
        raise ValueError("Missing keypad circles in the demonstration")
    scale = key_pitch(state, pixels, cal)
    points = [keypad(view, state[t], cal, scale) for t, view in zip(KEY_VIEWS, pixels, strict=True)]
    if any(p is None for p in points):
        raise ValueError("Could not register the reference keypad")
    return {
        "episode": EPISODE,
        "bezel": bezel,
        "demonstration": action,
        "scale": scale,
        "points": np.stack(points),
        "pixels": np.stack(pixels),
    }
