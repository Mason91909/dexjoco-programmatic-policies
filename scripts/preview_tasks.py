"""Render eleven native, illustrative DexJoCo runs in one synchronized GIF.

Run `python -m scripts.preview_tasks` from the repository root with the sim extra,
all ten demonstration templates and FFmpeg on PATH. These seeds are for display
only. For each task show the first native success, or the first failure if none
succeeded in four attempts. Each panel spans its own reset to termination,
sampled every six control steps and resampled to a common duration. For
success rates use the independent evaluation records instead.
"""

import argparse
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from zero_setup.controller import Controller, model_path
from zero_setup.sim import TASKS, rollout

TITLES = {
    "mouse": "Click mouse",
    "hammer": "Hammer nail",
    "water": "Water plant",
    "bucket": "Pick bucket",
    "glasses": "Fold glasses",
    "tongs": "Pinch tongs",
    "microwave": "Microwave",
    "assembly": "Assembly",
    "ipad": "Unlock iPad",
    "photo": "Photograph",
    "hanoi": "Hanoi",
}
SEEDS = range(99900, 99904)
SIZE = 248
STRIDE = 6
FRAMES = 72


def display_frames(times, images):
    """One fixed, square display crop per clip, calculated after the rollout."""
    # Most static wall and floor pixels have negligible variation. Bound the
    # moving area with a small margin, retaining enough background for context.
    selected = np.abs(np.subtract.outer(np.linspace(0, times[-1], FRAMES), times)).argmin(axis=1)
    low, high = images[0].copy(), images[0].copy()
    for i in selected:
        np.minimum(low, images[i], out=low)
        np.maximum(high, images[i], out=high)
    y, x = np.nonzero((high - low).max(axis=2) > 32)
    n = images[0].shape[0]
    top, left, width = 0, 0, n
    if x.size:
        a, b = np.percentile(np.column_stack((y, x)), [1, 99], axis=0)
        width = int(np.clip(1.12 * (b - a).max(), SIZE, n))
        top, left = np.clip((a + b - width) / 2, 0, n - width).astype(int)
    return np.stack(
        [
            cv2.resize(
                images[i][top : top + width, left : left + width],
                (SIZE, SIZE),
                interpolation=cv2.INTER_AREA,
            )
            for i in selected
        ]
    )


def capture(key, seed):
    """Record external RGB outside the controller while running the standard evaluator."""
    from dexjoco.tasks import CONFIG_MAPPING

    cv2.setNumThreads(1)
    task = TASKS[key]
    policy = Controller(key)
    env = CONFIG_MAPPING[task.name]().get_environment(
        policy_mode=True,
        render_mode="rgb_array",
        randomize=True,
        randomize_dynamics=False,
        seed=seed,
    )
    raw = env.unwrapped
    native_reset, native_step = env.reset, env.step
    times, frames = [], []
    step = 0
    render = None

    def add(rgb):
        if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise RuntimeError(f"No external frame for {key} at step {step}")
        times.append(step)
        frames.append(rgb.copy())

    def reset():
        nonlocal render
        obs, info = native_reset()
        renderer = getattr(raw, "_mj_viewer", None) or raw._viewer
        # Save the native renderer before rollout suppresses unrequested wrist frames.
        render = renderer.render
        add(obs["random_camera"])
        return obs, info

    def advance(action):
        nonlocal step
        result = native_step(action)
        step += 1
        obs, _, terminated, truncated, _ = result
        if step % STRIDE == 0 or terminated or truncated:
            frame = obs.get("random_camera")
            if frame is None:
                frame = render(render_mode="rgb_array", camera_id=raw._front_camera_id)
            add(frame)
        return result

    try:
        env.reset, env.step = reset, advance
        row = rollout(env, task, policy)
        if step != times[-1]:
            add(render(render_mode="rgb_array", camera_id=raw._front_camera_id))
        return row["success"], step, display_frames(times, frames)
    finally:
        env.reset, env.step = native_reset, native_step
        env.close()


def select(pool, key):
    first = None
    for seed in SEEDS:
        success, steps, frames = pool.apply(capture, (key, seed))
        print(f"{key} seed={seed} native_success={success} steps={steps}", flush=True)
        clip = (seed, success, steps, frames)
        if success:
            return clip
        if first is None:
            first = clip
    return first


# RGB palette for title bars and the legend. Use OpenCV's built-in vector font
# to avoid assuming that a particular system font is installed.
NAVY = (19, 39, 56)
WHITE = (248, 251, 255)
MUTED = (174, 205, 221)
MINT = (114, 238, 198)
AMBER = (255, 181, 109)
HEADER = 50
GAP = 4


def text(tile, label, x, y, scale, color=WHITE, *, bold=False, right=False):
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2 if bold else 1
    if right:
        x -= cv2.getTextSize(label, font, scale, thickness)[0][0]
    cv2.putText(tile, label, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def tile_header(title, seed, success, steps):
    # Supersample small lettering for consistent baselines and weights on GitHub.
    header = np.full((2 * HEADER, 2 * SIZE, 3), NAVY, np.uint8)
    text(header, title, 20, 42, 1.08, bold=True)
    text(
        header,
        "PASS" if success else "FAIL",
        2 * SIZE - 20,
        42,
        0.92,
        MINT if success else AMBER,
        right=True,
        bold=True,
    )
    text(header, f"Seed {seed}", 20, 80, 0.80, MUTED, bold=True)
    text(header, f"{steps} steps", 2 * SIZE - 20, 80, 0.8, MUTED, right=True, bold=True)
    return cv2.resize(header, (SIZE, HEADER), interpolation=cv2.INTER_AREA)


def legend(progress):
    tile = np.full(((HEADER + SIZE) * 2, SIZE * 2, 3), NAVY, np.uint8)
    text(tile, "DexJoCo", 32, 98, 1.95, bold=True)
    text(tile, "11 tasks  /  rand_full", 34, 156, 1.0, MINT, bold=True)
    cv2.line(tile, (34, 201), (2 * SIZE - 34, 201), (52, 83, 102), 2)
    text(tile, "Example runs", 34, 264, 1.19, bold=True)
    text(tile, "First pass in up to 4 tries", 34, 318, 0.85, MUTED, bold=True)
    text(tile, "Native result", 34, 361, 0.88, MUTED, bold=True)
    text(tile, "External camera", 34, 404, 0.88, MUTED, bold=True)
    text(tile, "Normalized time", 34, 493, 0.86, bold=True)
    text(tile, f"{progress:.0%}", 2 * SIZE - 34, 493, 0.86, MINT, right=True, bold=True)
    tile[518:530, 34 : 2 * SIZE - 34] = (52, 83, 102)
    tile[518:530, 34 : 34 + round((2 * SIZE - 68) * progress)] = MINT
    return cv2.resize(tile, (SIZE, HEADER + SIZE), interpolation=cv2.INTER_AREA)


def montage(clips):
    """Show each policy once and reserve the final tile for the legend."""
    h, w = HEADER + SIZE, SIZE
    canvas = np.full((3 * h + 2 * GAP, 4 * w + 3 * GAP, 3), (7, 21, 32), np.uint8)
    panels = []
    for i, (task, title) in enumerate(TITLES.items()):
        seed, success, steps, frames = clips[task]
        x, y = (i % 4) * (w + GAP), (i // 4) * (h + GAP)
        canvas[y : y + HEADER, x : x + w] = tile_header(title, seed, success, steps)
        panels.append((canvas[y + HEADER : y + h, x : x + w], frames))
    for frame in range(FRAMES):
        for panel, frames in panels:
            panel[:] = frames[frame]
        canvas[-h:, -w:] = legend(frame / (FRAMES - 1))
        yield canvas.copy()


def encode(clips, path):
    """Use a shared palette and ordered dithering to reduce flicker and GIF size."""
    height, width = 3 * (HEADER + SIZE) + 2 * GAP, 4 * SIZE + 3 * GAP
    path.parent.mkdir(parents=True, exist_ok=True)
    graph = (
        "split[a][b];[a]palettegen=max_colors=256[p];"
        "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
    )
    with subprocess.Popen(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            "10",
            "-i",
            "pipe:0",
            "-filter_complex_threads",
            "1",
            "-filter_complex",
            graph,
            "-threads",
            "1",
            "-loop",
            "0",
            "-final_delay",
            "80",
            "-f",
            "gif",
            str(path),
        ],
        stdin=subprocess.PIPE,
    ) as encoder:
        for frame in montage(clips):
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg could not encode the preview")
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.2f} MB)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("figures/tasks.gif"))
    args = parser.parse_args()
    if args.output.suffix.lower() != ".gif":
        parser.error("--output must be a GIF path")
    if not shutil.which("ffmpeg"):
        parser.error("Install FFmpeg to encode the animated preview")
    missing = [name for name in TITLES if name != "mouse" and not model_path(name).is_file()]
    if missing:
        parser.error(
            "Prepare missing models with python -m zero_setup.prepare --tasks " + " ".join(missing)
        )
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    cv2.setNumThreads(1)
    # Exactly one worker at a time. Isolate renderer contexts between episodes.
    with mp.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
        clips = {key: select(pool, key) for key in TITLES}
    encode(clips, args.output)


if __name__ == "__main__":
    main()
