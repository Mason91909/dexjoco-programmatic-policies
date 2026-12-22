"""Reference right-lens parallax and the final transport interval."""

import numpy as np

from .glasses import STEPS, lens
from .transfer import build

EPISODE = 12
REQUIRED_FRAMES = {"wrist": (0, 4, 8, 12, 16, *STEPS)}


def fit(action, state, frames, cal):
    template = build(state, frames, cal, STEPS, lens)
    deposit = np.argmin(state[len(action) // 2 :, 2]) + len(action) // 2
    template["fade"] = np.array([deposit - 85, deposit - 30])
    return template
