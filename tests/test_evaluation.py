"""Unit tests for the evaluation boundary. No simulator or graphics device required."""

import unittest
from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from zero_setup import evaluate
from zero_setup.sim import TASKS, environment_action, mouse_diagnostics, policy_inputs, rollout


def image():
    rgb = np.zeros((640, 640, 3), dtype=np.uint8)
    rgb[::2] = 255
    return rgb


class TestAdapter(unittest.TestCase):
    def test_right_then_left_poses_before_joint_targets(self):
        a = np.arange(44, dtype=float)
        a[3:6] = 0
        a[25:28] = [0, 0, np.pi]
        expected = np.r_[a[:3], 1, 0, 0, 0, a[22:25], 0, 0, 0, 1, a[6:22], a[28:44]]
        np.testing.assert_allclose(environment_action(a, TASKS["assembly"]), expected, atol=1e-14)
        np.testing.assert_equal(
            environment_action(a[:22], TASKS["mouse"]), np.r_[a[:3], 1, 0, 0, 0, a[6:22]]
        )
        with self.assertRaises(ValueError):
            environment_action(a, TASKS["mouse"])

    def test_whitelist_and_copy(self):
        for task in TASKS.values():
            n = 23 * len(task.wrists)
            key = task.wrists[0]
            obs = {"state": np.arange(n), key: image(), "random_camera": image()}
            q, frames = policy_inputs(obs, task, (key,))
            self.assertEqual(set(frames), {key})
            self.assertFalse(np.shares_memory(frames[key], obs[key]))
            self.assertFalse(np.shares_memory(q, obs["state"]))
            with self.assertRaises(ValueError):
                policy_inputs(obs, task, ("random_camera",))
            obs["state"] = np.arange(n + 8)
            with self.assertRaises(ValueError):
                policy_inputs(obs, task, (key,))


class TestMouseEvents(unittest.TestCase):
    def test_held_press_before_entry_is_not_an_ordered_click(self):
        d = mouse_diagnostics([(0, 1), (0, 1), (1, 1), (1, 0)])
        self.assertEqual(d["pressed_on_pad_first"], 3)
        self.assertEqual(d["held_steps_before_entry_press"], 2)
        self.assertTrue(d["held_before_entry_press"] and d["slid_in_pressed"])
        self.assertTrue(d["release_on_pad"])
        self.assertFalse(d["ordered_click"] or d["onpad_rising_edge"])

    def test_release_before_rising_edge_does_not_count(self):
        samples = [(0, 0), (1, 1), (1, 0), (1, 1)]
        d = mouse_diagnostics(samples)
        self.assertTrue(d["onpad_rising_edge"] and d["stable_pad_rising_edge"])
        self.assertTrue(d["release_on_pad"])
        self.assertFalse(d["ordered_click"])
        self.assertEqual(d["stable_press_first"], 4)
        complete = mouse_diagnostics(samples + [(1, 1), (1, 0)])
        self.assertTrue(complete["ordered_click"])
        self.assertEqual(complete["ordered_release_first"], 6)

    def test_leaving_pad_breaks_the_sequence(self):
        d = mouse_diagnostics([(1, 0), (1, 1), (0, 1), (1, 1), (1, 0)])
        self.assertFalse(d["ordered_click"])
        self.assertTrue(d["release_on_pad"])
        self.assertIsNone(mouse_diagnostics([(0, 0)])["pressed_on_pad_first"])


class _Scene:
    """Tiny native-adapter double with a forbidden field appended by default."""

    def __init__(self, warning=0, drift=0):
        self.proprio_keys = ["tcp_pose", "gripper_pose", "object"]
        self.unwrapped = self
        self._viewer = SimpleNamespace(render=image)
        self._model = SimpleNamespace(opt=SimpleNamespace(timestep=0.002))
        self._n_substeps = 10
        self._data = SimpleNamespace(warning=SimpleNamespace(number=[warning]))
        self._success_counter = 0
        self.drift = drift
        self.i = 0
        self.rendered = []

    def obs(self):
        rgb = self._viewer.render()
        self.rendered.append(rgb is not None)
        state = np.arange(46 if len(self.proprio_keys) == 2 else 61, dtype=float)
        return {"state": state, "wrist_left": rgb, "wrist_right": rgb, "forbidden": True}

    def reset(self):
        return self.obs(), {"forbidden": True}

    def step(self, action):
        self.i += 1
        self._data.time = 0.02 * self.i + self.drift
        self._success_counter = max(0, self.i - 1)
        return self.obs(), 123.0, self.i == 3, False, {"succeed": True}


class _Controller:
    held_from = None

    def __init__(self):
        self.commands = []
        self.observations = []

    def needs(self):
        return {0: ("wrist_left", "wrist_right"), 2: ("wrist_right",)}.get(len(self.commands), ())

    def command(self, robot, views):
        self.observations.append((len(robot), tuple(views)))
        a = np.zeros(44)
        a[:3] = [100, 200, 300]  # first pose is not compared to zero
        a[22:25] = [3 * len(self.commands), 4 * len(self.commands), 0]
        self.commands.append(a)
        return a


class TestRollout(unittest.TestCase):
    def test_observation_schedule_and_digests(self):
        scene, controller = _Scene(), _Controller()
        r = rollout(scene, TASKS["assembly"], controller)
        self.assertEqual(scene.rendered, [True, False, True, False])
        self.assertEqual(
            controller.observations,
            [(46, ("wrist_left", "wrist_right")), (46, ()), (46, ("wrist_right",))],
        )
        self.assertTrue(r["success"])
        self.assertFalse(r["unstable"])
        self.assertEqual(r["diagnostics"]["max_xyz_step_m"], 5.0)
        self.assertEqual(r["diagnostics"]["peg_bottom_contact_first"], 2)
        buf = np.asarray(controller.commands, dtype="<f8").tobytes()
        self.assertEqual(r["actions_sha256"], sha256(buf).hexdigest())
        self.assertIs(scene._viewer.render, image)

    def test_fail_closed_on_drift(self):
        scene = _Scene()
        scene.proprio_keys.reverse()
        with self.assertRaises(ValueError):
            rollout(scene, TASKS["assembly"], _Controller())

    def test_numeric_failure_overrides_score(self):
        for scene in (_Scene(warning=1), _Scene(drift=0.1), _Scene(drift=np.nan)):
            r = rollout(scene, TASKS["assembly"], _Controller())
            self.assertTrue(r["unstable"])
            self.assertFalse(r["success"])
            self.assertEqual(r["steps"], 1)


class TestResume(unittest.TestCase):
    def test_modified_records_and_incompatible_modes_rejected(self):
        src = {"mouse_mode": "push"}
        signature = evaluate.digest(src)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "mouse/17.json"
            job = (path, "mouse", 17, signature, "push")
            with (
                patch.object(evaluate, "provenance", return_value=src),
                patch.object(evaluate, "evaluate_episode", return_value={"success": False}),
            ):
                row = evaluate._run(job)
            self.assertEqual(evaluate.read_record(*job), row)
            for invalid in (
                (path, "mouse", 18, signature, "push"),
                (path, "mouse", 17, "changed", "push"),
                (path, "mouse", 17, signature, "click"),
            ):
                with self.assertRaises(ValueError):
                    evaluate.read_record(*invalid)
            row["success"] = True
            evaluate._write_record(path, row)
            with self.assertRaises(ValueError):
                evaluate.read_record(*job)

    def test_invalid_combinations_rejected(self):
        for argv in (
            ["--tasks", "hammer", "--mouse-mode", "click"],
            ["--tasks", "mouse", "mouse"],
            ["--count", "0"],
            ["--start", "-1"],
        ):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                evaluate.main(argv)


if __name__ == "__main__":
    unittest.main()
