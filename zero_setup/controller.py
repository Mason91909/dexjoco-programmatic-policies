"""Policy boundary. No simulator imports, random seeds, rewards or object poses."""

import importlib
import json
import os
from pathlib import Path
from types import MappingProxyType

import numpy as np
from scipy.spatial.transform import Rotation

PACKAGE = Path(__file__).resolve().parent
WRISTS = {
    "mouse": ("wrist",),
    "hammer": ("wrist",),
    "water": ("wrist",),
    "bucket": ("wrist",),
    "glasses": ("wrist",),
    "tongs": ("wrist",),
    "ipad": ("wrist_left", "wrist_right"),
    "photo": ("wrist_left", "wrist_right"),
    "hanoi": ("wrist_left", "wrist_right"),
    "assembly": ("wrist_left", "wrist_right"),
    "microwave": ("wrist_left", "wrist_right"),
}


def model_path(task):
    """Templates live outside git. Use an override for read-only installations."""
    if task not in WRISTS:
        raise ValueError(f"Unknown task {task!r}")
    base = Path(os.environ.get("DEXJOCO_POLICY_MODELS", PACKAGE / "models")).expanduser()
    return base / f"{task}.npz"


def hold(q):
    """Hold the measured pose if the initial observation cannot be used."""
    count = len(q) // 23

    def side(i):
        pose = q[7 * i : 7 * i + 7]
        hand = q[7 * count + 16 * i : 7 * count + 16 * (i + 1)]
        return np.r_[pose[:3], Rotation.from_quat(pose[3:], scalar_first=True).as_rotvec(), hand]

    return np.concatenate([side(i) for i in range(count)])


def default_calibration(k):
    config = json.loads((PACKAGE / "calibration.json").read_text(encoding="utf-8"))
    return config["single" if len(WRISTS[k]) == 1 else "dual"]


def read_model(task):
    if task == "mouse":
        return {}
    p = model_path(task)
    if not p.is_file():
        raise FileNotFoundError(f"Missing {p}. Run python -m zero_setup.prepare --tasks {task}")
    with np.load(p, allow_pickle=False) as items:
        return {n: items[n] for n in items.files}


class Controller:
    """One instance per episode. Request images with needs() before each command()."""

    def __init__(self, task, calibration=None, model=None, *, mouse_mode="push", replay=False):
        if task not in WRISTS:
            raise ValueError(f"Expected one of {tuple(WRISTS)}")
        if mouse_mode not in ("push", "click") or (task != "mouse" and mouse_mode != "push"):
            raise ValueError("click mode is only available for mouse")
        self.task = task
        self.wrists = WRISTS[task]
        self.d = 23 * len(self.wrists)
        self.cal = default_calibration(task) if calibration is None else dict(calibration)
        module = "click" if mouse_mode == "click" else task
        if replay:
            if task in ("mouse", "hammer", "microwave", "assembly"):
                raise ValueError("Replay is defined only for the seven additional tasks")
            module = "replay"
        self.program = importlib.import_module(f"zero_setup.{module}")
        self.frames = {0: self.wrists, **self.program.FRAMES}
        if not all(key in self.wrists for views in self.frames.values() for key in views):
            raise ValueError("Only wrist observations are available")
        self.obs = {}
        self.t = 0
        self.last = None
        self.seq = None
        self.held_from = None
        self.model = MappingProxyType(read_model(task) if model is None else dict(model))

    def needs(self):
        """Names of RGB frames required at the current zero-based control step."""
        return tuple(self.frames.get(self.t, ()))

    def command(self, state, images):
        """Consume one proprioceptive sample and any requested RGB, emit absolute targets."""
        q = np.asarray(state, dtype=np.float64)
        if q.shape != (self.d,) or not np.isfinite(q).all():
            raise ValueError(f"Expected a finite {self.d}-D robot state")
        for i in range(len(self.wrists)):
            if not np.isclose(np.linalg.norm(q[7 * i + 3 : 7 * i + 7]), 1.0, atol=1.0e-3):
                raise ValueError("Expected unit wxyz quaternions")
        if set(images) != set(self.needs()):
            raise ValueError(f"Expected only these wrist views: {self.needs()}")
        for im in images.values():
            if not isinstance(im, np.ndarray) or im.shape != (640, 640, 3) or im.dtype != np.uint8:
                raise ValueError("Expected 640 x 640 uint8 RGB")
        self.obs.update({k: im.copy() for k, im in images.items()})
        self.obs["state"] = q.copy()
        if self.seq is None:
            self.seq = iter(self.program.plan(self.obs, self.cal, self.model))
        a = next(self.seq, None)
        if a is None:
            if self.held_from is None:
                self.held_from = self.t
            a = self.last if self.last is not None else hold(q)
        self.last = np.array(a, dtype=float, copy=True)
        if self.last.shape != (22 * len(self.wrists),) or not np.isfinite(self.last).all():
            raise ValueError("Invalid command")
        self.t += 1
        return self.last.copy()
