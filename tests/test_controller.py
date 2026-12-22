"""Controller contract and synthetic geometry. No downloads, templates or simulator."""

import numpy as np
import pytest

from zero_setup import assembly, fit_hammer, mouse
from zero_setup.controller import Controller

WRIST = ("wrist",)
PAIR = ("wrist_left", "wrist_right")


def robot(arms=1):
    # Distinct hand targets and rotations catch swapped arms and xyzw/wxyz mistakes.
    right = [0.1, -0.2, 1.2, 1, 0, 0, 0]
    left = [-0.3, 0.4, 1.1, np.sqrt(0.5), 0, np.sqrt(0.5), 0]
    fingers = np.arange(16) / 20
    if arms == 1:
        return np.r_[right, fingers]
    return np.r_[right, left, fingers, -fingers]


def images(keys):
    return {key: np.zeros((640, 640, 3), np.uint8) for key in keys}


@pytest.mark.parametrize(
    "task,mode,wrists,extra",
    [
        ("mouse", "push", WRIST, dict.fromkeys((20, 40, 50, 60, 70, 90, 100), WRIST)),
        ("mouse", "click", WRIST, dict.fromkeys((20, 40, 50, 60, 70, 90, 100), WRIST)),
        ("hammer", "push", WRIST, dict.fromkeys((24, 28, 32, 36), WRIST)),
        ("assembly", "push", PAIR, {45: PAIR}),
        ("microwave", "push", PAIR, {55: ("wrist_right",)}),
    ],
)
def test_view_schedule_and_policy_boundary(task, mode, wrists, extra, monkeypatch):
    """Exercise the real clock and sensor schedule with an observation spy."""
    policy = Controller(task, mouse_mode=mode, model={})
    assert policy.program.__name__ == f"zero_setup.{'click' if mode == 'click' else task}"
    q = robot(len(wrists))
    schedule = {0: wrists, **extra}
    latest = {}

    def plan(obs, cal, model):
        for t in range(max(extra) + 2):
            # Only the latest requested RGB per wrist and the current robot are visible.
            assert set(obs) == {"state", *wrists}
            assert obs["state"].shape == (23 * len(wrists),)
            assert obs["state"][0] == t
            for key in wrists:
                assert obs[key][0, 0, 0] == latest[key]
            yield np.zeros(22 * len(wrists))

    monkeypatch.setattr(policy.program, "plan", plan)
    for t in range(max(extra) + 2):
        assert policy.needs() == schedule.get(t, ())
        q[0] = t
        views = images(policy.needs())
        for key, frame in views.items():
            frame[0, 0, 0] = t
            latest[key] = t
        result = policy.command(q, views)
        assert result.shape == (22 * len(wrists),)
        assert not np.shares_memory(q, policy.obs["state"])
        for frame in views.values():
            frame.fill(255)  # caller may reuse its buffer before the next observation
    assert policy.held_from is None


@pytest.mark.parametrize("task,arms", [("hammer", 1), ("assembly", 2)])
def test_reject_full_scene_state_and_invalid_proprioception(task, arms):
    policy = Controller(task, model={})
    q = robot(arms)
    views = images(policy.needs())
    invalid = [np.r_[q, np.zeros(15)], q[:-1], q[None, :], np.r_[q[:-1], np.nan]]
    for i in range(arms):
        bad = q.copy()
        bad[7 * i + 3 : 7 * i + 7] *= 2
        invalid.append(bad)
    for state in invalid:
        with pytest.raises(ValueError):
            policy.command(state, views)
    assert policy.t == 0 and policy.obs == {}


def test_reject_unknown_fields_and_malformed_images(monkeypatch):
    policy = Controller("mouse", model={})
    views = images(WRIST)
    for bad in (
        {},
        {**views, "object_pose": np.zeros(7)},
        {**views, "random_camera": views["wrist"]},
        {"wrist": views["wrist"].astype(np.float32)},
        {"wrist": views["wrist"][:, :, 0]},
        {"wrist": views["wrist"][:320]},
    ):
        with pytest.raises(ValueError):
            policy.command(robot(), bad)
    assert policy.t == 0 and policy.obs == {}
    monkeypatch.setattr(mouse, "FRAMES", {5: ("segmentation",)})
    with pytest.raises(ValueError, match="wrist"):
        Controller("mouse", model={})


def test_only_mouse_supports_click_and_no_unknown_tasks():
    for task, mode in [("assembly", "click"), ("mouse", "unknown"), ("unknown", "push")]:
        with pytest.raises(ValueError):
            Controller(task, model={}, mouse_mode=mode)


@pytest.mark.parametrize("command", [np.zeros(23), np.zeros((1, 22)), np.full(22, np.inf)])
def test_invalid_policy_output_raises(command, monkeypatch):
    policy = Controller("mouse", model={})
    monkeypatch.setattr(mouse, "plan", lambda *_: iter([command]))
    with pytest.raises(ValueError, match="Invalid command"):
        policy.command(robot(), images(WRIST))


def test_dual_hold_converts_pose_and_preserves_hand_order(monkeypatch):
    policy = Controller("assembly", model={})
    monkeypatch.setattr(assembly, "plan", lambda *_: iter(()))
    q = robot(2)
    expected = np.r_[q[:3], 0, 0, 0, q[14:30], q[7:10], 0, np.pi / 2, 0, q[30:]]
    result = policy.command(q, images(PAIR))
    np.testing.assert_allclose(result, expected)
    result.fill(123)
    q[0] += 1
    np.testing.assert_allclose(policy.command(q, {}), expected)
    assert policy.held_from == 0


@pytest.mark.parametrize("mode", ["push", "click"])
def test_missing_pad_holds_pose_without_a_template(mode, tmp_path, monkeypatch):
    monkeypatch.setenv("DEXJOCO_POLICY_MODELS", str(tmp_path))
    policy = Controller("mouse", mouse_mode=mode)
    q = robot()
    command = policy.command(q, images(WRIST))
    np.testing.assert_allclose(command, np.r_[q[:3], 0, 0, 0, q[7:]])
    assert policy.held_from == 0


# The z-axis half turn cancels the wrist mount rotation for an identity flange.
DOWNWARD = {
    "camera_offset_m": [0, 0, 0],
    "camera_quat_wxyz": [0, 0, 0, 1],
    "principal_px": [319.5, 319.5],
    "fov_y_deg": 90,
}


def test_stationary_mouse_camera_returns_home_before_giving_up():
    policy = Controller("mouse", calibration=DOWNWARD, model={})
    q = robot()
    y, x = np.ogrid[:640, :640]
    frame = np.zeros((640, 640, 3), np.uint8)
    frame[(x - 320) ** 2 + (y - 320) ** 2 < 100**2] = [255, 0, 255]
    # Simulate seeing a pad but no wheel, with the commanded motion never executed.
    commands = [policy.command(q, {k: frame for k in policy.needs()}) for _ in range(171)]
    assert not np.allclose(commands[0][:3], q[:3])
    np.testing.assert_allclose(commands[100][:3], q[:3])
    np.testing.assert_array_equal(commands[-1], commands[-2])
    assert policy.held_from == 170


def test_synthetic_wrist_views_recover_point_and_reject_bad_baselines():
    point = np.array([0.08, -0.07, 0.2])
    origins = np.array([[-0.2, 0, 1.2], [0, 0.25, 1.2], [0.24, 0, 1.1], [0, -0.2, 1.3]])
    # Generate pixels analytically. At 90 degrees vertical FoV, the focal length is 320 px.
    ratios = (point[:2] - origins[:, :2]) / (origins[:, 2:] - point[2])
    pixels = np.array(DOWNWARD["principal_px"]) + ratios * [320, -320]
    observations = []
    for eye, uv in zip(origins, pixels, strict=True):
        camera, rays = mouse._camera(np.r_[eye, 1, 0, 0, 0], DOWNWARD, 640)
        observations.append((camera, rays(uv[None])[0]))
    outlier = (origins[0], np.array([0.8, -0.9]))
    np.testing.assert_allclose(mouse.triangulate([*observations, outlier]), point, atol=1e-10)
    assert mouse.triangulate(observations[:2]) is None
    assert mouse.triangulate([observations[0]] * 4) is None

    poses = np.c_[origins, np.zeros_like(origins)]
    estimate = fit_hammer.triangulate(poses, dict(enumerate(pixels)), DOWNWARD)
    np.testing.assert_allclose(estimate, point, atol=1e-10)
    with pytest.raises(ValueError, match="parallax"):
        fit_hammer.triangulate(poses, {0: pixels[0], 1: pixels[0]}, DOWNWARD)
