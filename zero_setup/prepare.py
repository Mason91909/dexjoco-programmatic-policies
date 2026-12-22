"""Rebuild the single-demonstration templates from public DexJoCo shards."""

import argparse
import hashlib
import importlib
import importlib.util
import tempfile
from pathlib import Path

import numpy as np

from .controller import WRISTS, default_calibration, model_path

DATASET = "DexJoCo/DexJoCo-Datasets-LeRobot"
REVISION = "5a57c54e55dc5858dd9fb949c5f67c0c9716e6b3"
FOLDER = "dexjoco_lerobot_datasets_rand_full"
TASKS = {
    "hammer": "hammer_nail",
    "microwave": "bimanual_microwave_cook",
    "assembly": "bimanual_assembly",
}
META = "meta/episodes/chunk-000/file-000.parquet"
DATA = "data/chunk-000/file-000.parquet"

# SHA-256 digests of the LFS objects at REVISION. Only fetch the shards named
# here. Each task uses data, episode metadata and one video per wrist.
SHARDS = {
    "hammer": {
        META: "4dd81a35a6dce677a8d23a9c9b519aa22e8eedc407d0e165ac6f335a140db59d",
        DATA: "485b3d70bb08a8adb24493385f886336133785e2568dcfe7f6dbcb70128e134e",
        "videos/observation.images.wrist/chunk-000/file-000.mp4": "fe71cf3cd734e6fde226fe1bf62705eaefc9d9b4ec7b5721107d04e3956d64c8",
    },
    "microwave": {
        META: "1373645e85d9a30b302cf5fa79c0f4b4fda7cb082e9b6e17a0e98e48eab05426",
        DATA: "1f4f77555dd391b6bd553d7fa55c6c7de0ecec4bf702e0ea523685fe986fef66",
        "videos/observation.images.wrist_left/chunk-000/file-000.mp4": "7871f82acb6751424024c645dca319844ac095f7c128aaef77efbe517bb573e8",
        "videos/observation.images.wrist_right/chunk-000/file-001.mp4": "fffa37b865808755a90403aac27993e52617a3c319cf44e52f6150408e722c25",
    },
    "assembly": {
        META: "7a12ac04160c494b22841edd84d38f8c47e537d8ca2acc0d1ffe5a65067ff786",
        DATA: "3e26793f32ddb8c47052dc6287037cedbfb073f15a6196394495f8a2c7bf27ab",
        "videos/observation.images.wrist_left/chunk-000/file-001.mp4": "63527cf5df7472af16658e95b8fc26da57a0dc8b8ed35fddf6b7a2c81cb42a98",
        "videos/observation.images.wrist_right/chunk-000/file-001.mp4": "f29ec656a5a61010181ea53293e6c53aebf962a597260c7001c1e707b78e20bb",
    },
}


def source_files(task, data=None, cache_dir=None):
    """Return verified paths. Supplying local data disables network access."""
    if data is None:
        from huggingface_hub import hf_hub_download
    else:
        data = Path(data).expanduser()
        if (data / FOLDER).is_dir():
            data = data / FOLDER
    paths = {}
    for name, digest in SHARDS[task].items():
        relative = f"{TASKS[task]}/{name}"
        if data is None:
            path = Path(
                hf_hub_download(
                    repo_id=DATASET,
                    repo_type="dataset",
                    filename=f"{FOLDER}/{relative}",
                    revision=REVISION,
                    cache_dir=cache_dir,
                )
            )
        else:
            path = data / relative
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Check --data or omit it to download.")
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch for {path}. Use revision {REVISION}.")
        paths[name] = path
    return paths


def read_video(path, start, steps):
    """Decode indexed frames relative to an episode start in a shared video."""
    import av

    wanted = set(steps)
    last = max(wanted)
    images = {}
    with av.open(str(path)) as movie:
        stream = movie.streams.video[0]
        stream.thread_count = 2
        movie.seek(int(start / stream.time_base), stream=stream)
        for frame in movie.decode(stream):
            elapsed = frame.pts * float(stream.time_base) - start
            t = round(elapsed * float(stream.average_rate))
            if t in wanted:
                images[t] = frame.to_ndarray(format="rgb24")
            if t >= last:
                break
    if missing := wanted - images.keys():
        raise ValueError(f"Missing frames {sorted(missing)} in {path}")
    return images


def load_demo(paths, episode, required_frames):
    """Select robot states, actions and the requested wrist RGB frames."""
    import pyarrow.parquet as pq

    filters = [("episode_index", "=", episode)]
    prefixes = {view: f"videos/observation.images.{view}" for view in required_frames}
    columns = ["length"] + [
        f"{p}/{name}"
        for p in prefixes.values()
        for name in ("chunk_index", "file_index", "from_timestamp")
    ]
    (meta,) = pq.read_table(paths[META], filters=filters, columns=columns).to_pylist()
    data = pq.read_table(
        paths[DATA],
        filters=filters,
        columns=["frame_index", "action", "observation.state"],
    ).sort_by("frame_index")
    action = np.array(data["action"].to_pylist())
    state = np.array(data["observation.state"].to_pylist())
    n, arms = meta["length"], len(prefixes)
    if action.shape != (n, 22 * arms) or state.shape != (n, 23 * arms):
        raise ValueError(f"Unexpected action/state dimensions in episode {episode}")
    if not np.array_equal(data["frame_index"].to_numpy(), np.arange(n)):
        raise ValueError(f"Non-contiguous frame indices in episode {episode}")
    frames = {}
    for view, prefix in prefixes.items():
        chunk, index = meta[prefix + "/chunk_index"], meta[prefix + "/file_index"]
        name = f"{prefix}/chunk-{chunk:03}/file-{index:03}.mp4"
        frames[view] = read_video(
            paths[name], meta[prefix + "/from_timestamp"], required_frames[view]
        )
    return action, state, frames


def prepare(task, *, data=None, cache_dir=None, output=None):
    """Build a template atomically so an interrupted run leaves the old one intact."""
    if task == "mouse":
        return None
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}")
    # Check the readers before downloading any large video files.
    for package in ("av", "pyarrow"):
        if importlib.util.find_spec(package) is None:
            raise ModuleNotFoundError(f"Missing {package}", name=package)
    import cv2

    cv2.setNumThreads(1)
    builder = importlib.import_module(f".fit_{task}", __package__)
    paths = source_files(task, data, cache_dir)
    demo = load_demo(paths, builder.EPISODE, builder.REQUIRED_FRAMES)
    model = builder.fit(*demo, default_calibration(task))
    dest = model_path(task) if output is None else Path(output).expanduser() / f"{task}.npz"
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / dest.name
        np.savez_compressed(path, **model)
        path.replace(dest)
    return dest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=tuple(WRISTS),
        default=list(TASKS),
        help="Tasks to prepare. Mouse requires no template.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        help=f"Local {FOLDER} directory. Omit to download only required shards.",
    )
    parser.add_argument("--cache-dir", "--cache", type=Path, help="Hugging Face download cache.")
    parser.add_argument(
        "--output",
        type=Path,
        help="Template directory. Defaults to DEXJOCO_POLICY_MODELS or zero_setup/models.",
    )
    args = parser.parse_args(argv)
    for task in dict.fromkeys(args.tasks):
        try:
            path = prepare(task, data=args.data, cache_dir=args.cache_dir, output=args.output)
        except ModuleNotFoundError as exc:
            parser.error(
                f"Missing {exc.name}. Install the data extra with python -m pip install -e '.[data]'"
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(f"{task}: {path if path else 'no template required'}", flush=True)


if __name__ == "__main__":
    main()
