"""Paired open-loop control. Send the selected demonstration unchanged."""

FRAMES = {}


def plan(obs, cal, model):
    # The reset views are logged by the evaluator. This control uses no sensory input.
    yield from model["demonstration"]
