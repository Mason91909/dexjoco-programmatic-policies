"""Check the operational definitions without running a physics environment."""

import numpy as np
import pytest

from scripts.audit_glasses import diagnose as glasses
from scripts.audit_tongs import diagnose as tongs
from scripts.tongs_timing import retime


def test_full_cycle_needs_a_lifted_open_before_and_after_the_press():
    result = tongs(
        [
            (0.11, False, 0),
            (-0.08, True, 1),
            (0.1, True, 1),
            (-0.07, True, 2),
            (0.1, True, 2),
            (-0.07, True, 3),
        ]
    )
    assert result["final_lift_presses"] == 2
    assert result["final_lift_cycles"] == 1
    assert result["native_press_steps"] == "2|4|6"


def test_lowering_tool_resets_only_the_strict_lift_history():
    result = tongs([(0.1, True, 0), (-0.07, True, 1), (0.1, True, 1), (0.1, False, 1)])
    assert result["final_lift_cycles"] == 0
    assert result["native_press_steps"] == "2"


def test_retiming_preserves_every_wrist_target_and_prefix():
    demo = np.arange(401 * 22).reshape(401, 22).astype(float)
    changed = retime(demo)
    np.testing.assert_array_equal(changed[:, :6], demo[:, :6])
    np.testing.assert_array_equal(changed[:95], demo[:95])
    assert not np.array_equal(changed[95:, 6:], demo[95:, 6:])


def test_glasses_require_50_uninterrupted_simultaneous_steps():
    inside = (0.145, -0.145, -0.045)
    samples = [(1.2, 1.2, inside, i, False, False) for i in range(1, 50)]
    samples += [(1.1, 1.2, inside, 0, False, False)]
    samples += [(1.2, 1.2, inside, i, i == 50, i == 50) for i in range(1, 51)]
    result = glasses(samples)
    assert result["hold_first"] == 100
    assert result["simultaneous_longest"] == 50
    with pytest.raises(RuntimeError, match="counter"):
        glasses([(1.2, 1.2, (0.146, 0, 0), 1, False, False)])
