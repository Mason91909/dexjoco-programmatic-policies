"""Experimental mouse controller. Use estimated pad geometry to schedule finger lifts."""

import numpy as np

from . import mouse

FRAMES = mouse.FRAMES


def lift_and_tap(step, start, direction, stroke, stride, radius, top, surface):
    """Retain the approach, unload the fingers near the rim, then tap while advancing."""
    height = (top + surface) * 0.5
    near_edge = stroke - 1.30 * radius
    for i in range(int(np.ceil(stroke / stride)) + 60):
        travel = min(i * stride, stroke)
        z = height
        if travel >= near_edge:
            phase = (i - int(np.ceil(near_edge / stride))) % 10
            if phase < 5:
                z = top + mouse.TIP * 1.5
        yield step(np.r_[start + travel * direction, z])


def plan(obs, cal, model):
    yield from mouse.plan(obs, cal, model, finish=lift_and_tap)
