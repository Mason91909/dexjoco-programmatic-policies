"""Synthetic checks for programs with paired replay controls. No DexJoCo, GPU or dataset."""

import sys
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from zero_setup import controller, evaluate, prepare, sim

# Independent of the controller's camera map and the evaluator's task table.
SINGLE = ("wrist",)
DUAL = ("wrist_left", "wrist_right")
EXPECTED = {
    "bucket": ("pick_bucket", 1200, SINGLE),
    "tongs": ("pinch_tongs", 1000, SINGLE),
    "glasses": ("fold_glasses", 1200, SINGLE),
    "water": ("water_plant", 1000, SINGLE),
    "ipad": ("bimanual_unlock_ipad", 1200, DUAL),
    "photo": ("bimanual_photograph", 1000, DUAL),
    "hanoi": ("bimanual_hanoi", 1500, DUAL),
}


def robot(arms):
    q = np.zeros(23 * arms)
    q[3] = 1.0
    if arms == 2:
        q[10] = 1.0
    return q


def image():
    rgb = np.zeros((640, 640, 3), dtype=np.uint8)
    rgb[::2] = 255
    return rgb


def test_full_preparation_and_replay_coverage():
    assert set(sim.EXTRA_TASKS) == set(EXPECTED)
    assert set(sim.MAIN_TASKS) == {"mouse", "hammer", "assembly", "microwave"}
    assert set(prepare.DEFAULT_TASKS) == set(sim.TASKS) - {"mouse"}
    for key in sim.MAIN_TASKS:
        with pytest.raises(ValueError):
            controller.Controller(key, model={}, replay=True)
    with pytest.raises(SystemExit):
        evaluate.main(["--tasks", "tongs", "hammer", "--replay"])


@pytest.mark.parametrize("key", EXPECTED)
def test_native_contract_and_shards(key):
    name, limit, wrists = EXPECTED[key]
    assert sim.TASKS[key] == sim.Task(name, limit, wrists)
    assert controller.WRISTS[key] == wrists
    assert prepare.TASKS[key] == name
    shards = prepare.SHARDS[key]
    assert set(shards) == {prepare.DATA, prepare.META} | {
        f"videos/observation.images.{cam}/chunk-000/file-000.mp4" for cam in wrists
    }
    for checksum in shards.values():
        assert len(bytes.fromhex(checksum)) == 32


@pytest.mark.parametrize("key", EXPECTED)
def test_replay_uses_raw_commands_and_holds_the_last(key):
    wrists = EXPECTED[key][2]
    q = robot(len(wrists))
    commands = np.arange(3 * 22 * len(wrists), dtype=float).reshape(3, -1) / 100
    model = {"demonstration": commands.copy(), "action": -commands}
    policy = controller.Controller(key, model=model, replay=True)
    for i in range(5):
        assert policy.needs() == (wrists if i == 0 else ())
        q[0] = 0.03 * i
        views = {cam: image() for cam in policy.needs()}
        result = policy.command(q, views)
        np.testing.assert_array_equal(result, commands[min(i, 2)])
        assert policy.held_from == (None if i < 3 else 3)
        result.fill(0)  # A consumer may reuse its buffer without changing the next hold.
    np.testing.assert_array_equal(model["demonstration"], commands)


@pytest.mark.parametrize("key", ["tongs", "ipad"])
def test_prepare_keeps_original_even_when_fit_mutates_input(key, tmp_path, monkeypatch):
    wrists = EXPECTED[key][2]
    original = np.arange(44 * len(wrists), dtype=float).reshape(2, -1)
    frames = {cam: (0,) for cam in wrists}

    def fit(action, state, images, cal):
        action[:] = -1
        return {"action": action, "demonstration": action, "episode": -1}

    builder = SimpleNamespace(EPISODE=17, REQUIRED_FRAMES=frames, fit=fit)
    monkeypatch.setitem(sys.modules, f"zero_setup.fit_{key}", builder)
    # No optional video or Parquet imports. Exercise the real writer and controller loader.
    monkeypatch.setattr(prepare.importlib.util, "find_spec", lambda name: True)
    monkeypatch.setattr(prepare, "source_files", lambda *args: {})
    monkeypatch.setattr(prepare, "load_demo", lambda *args: (original.copy(), None, {}))
    monkeypatch.setenv("DEXJOCO_POLICY_MODELS", str(tmp_path))
    prepare.prepare(key)
    policy = controller.Controller(key, replay=True)
    assert policy.model["episode"] == 17
    np.testing.assert_array_equal(policy.model["demonstration"], original)
    np.testing.assert_array_equal(policy.model["action"], -np.ones_like(original))


@pytest.mark.parametrize("key", ["water", "ipad", "hanoi"])
def test_early_failure_and_renderer_restore(key, monkeypatch):
    """Stop on native failure even with a positive reward and a long remaining horizon."""
    name, _, wrists = EXPECTED[key]
    renderer = SimpleNamespace(render=image)
    scene = SimpleNamespace(
        proprio_keys=["tcp_pose", "gripper_pose", "object_pose"],
        _viewer=None if key == "water" else renderer,
        _mj_viewer=renderer if key == "water" else None,
        _model=SimpleNamespace(opt=SimpleNamespace(timestep=0.002)),
        _n_substeps=10,
        _data=SimpleNamespace(warning=SimpleNamespace(number=[0])),
        closed=False,
    )
    scene.unwrapped = scene
    commands = np.zeros((3, 22 * len(wrists)))
    commands[0, 0] = 0.1

    def environment(**kwargs):
        assert kwargs == {
            "policy_mode": True,
            "render_mode": "rgb_array",
            "randomize": True,
            "randomize_dynamics": False,
            "seed": 17,
        }
        return scene

    def reset():
        assert scene.proprio_keys == ["tcp_pose", "gripper_pose"]
        obs = {cam: renderer.render() for cam in wrists}
        return dict(obs, state=robot(len(wrists)), random_camera=image()), {"hidden": True}

    def step(action):
        assert renderer.render() is None
        assert action.shape == (23 * len(wrists),)
        scene._data.time = 0.02
        return {}, 1.0, True, False, {"succeed": False}

    scene.reset = reset
    scene.step = step
    scene.close = lambda: setattr(scene, "closed", True)
    tasks = SimpleNamespace(
        CONFIG_MAPPING={name: lambda: SimpleNamespace(get_environment=environment)}
    )
    monkeypatch.setitem(sys.modules, "dexjoco.tasks", tasks)
    row = sim.evaluate_episode(key, 17, replay=True, model={"demonstration": commands})
    assert row["steps"] == 1 and not row["success"] and not row["unstable"]
    assert row["actions_sha256"] == sha256(commands[0].astype("<f8").tobytes()).hexdigest()
    assert [(t, cam) for t, cam, _ in row["rgb"]] == [(0, cam) for cam in wrists]
    assert renderer.render is image and scene.closed


@pytest.mark.parametrize("key", ["water", "photo"])
def test_evaluator_and_controller_independently_reject_extra_state(key):
    wrists = EXPECTED[key][2]
    policy = controller.Controller(key, model={}, replay=True)
    frames = {cam: image() for cam in wrists}
    extended = np.r_[robot(len(wrists)), np.arange(7)]
    with pytest.raises(ValueError):
        sim.policy_inputs(dict(frames, state=extended), sim.TASKS[key], wrists)
    with pytest.raises(ValueError):
        policy.command(extended, frames)
    assert policy.t == 0 and policy.obs == {}
