"""Rebuild the single-demonstration templates from public DexJoCo shards."""

import argparse
import hashlib
import importlib
import importlib.util
import tempfile
from pathlib import Path

import numpy as np

from .controller import WRISTS, default_calibration, model_path
from .sim import EXTRA_TASKS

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


# Leave the original preparer default unchanged. The extension is opt-in.
DEFAULT_TASKS = tuple(TASKS)
TASKS.update({key: spec.name for key, spec in EXTRA_TASKS.items()})
SHARDS.update(
    {
        "water": {
            "data/chunk-000/file-000.parquet": "35040b2455260b21044afa2a233a6e20e75a50ef93caf79b1f232834f6eb7851",
            "meta/episodes/chunk-000/file-000.parquet": "99d8fe73e9d6e7ba041870d5c44d8e0bc90ca53863f34bb4ffe0a2cb251996bc",
            "videos/observation.images.wrist/chunk-000/file-000.mp4": "605f36cd6f754e24a1dde67fcf7d8ed34c9a06cf16594c28133013b4f0b0d353",
        },
        "ipad": {
            "data/chunk-000/file-000.parquet": "abb5bfea111b0575a3010842bfbfb722bb55b424234c27608008b0b195cbc439",
            "meta/episodes/chunk-000/file-000.parquet": "0b5d1c71d340249bd1022291789d850ad88508e69dd9a25cda89ce82afb16f6a",
            "videos/observation.images.wrist_left/chunk-000/file-000.mp4": "a4107878c9db32f7ce40a05532a7c05d3d865cee281f3cfff53a1296c015a6b6",
            "videos/observation.images.wrist_right/chunk-000/file-000.mp4": "3fd94e441c8fe183d05a133f1b706fc37117ded3eb7749ceaf3d5cbc1c821826",
        },
        "bucket": {
            "data/chunk-000/file-000.parquet": "6a541ce37bb719cf03d201b5fdc4734f3c09c538473cdc7bdd534b54a1358ff0",
            "meta/episodes/chunk-000/file-000.parquet": "b8b4c01756121e2a856001594cb15e3108f763d80a408e2aeddeba8289443a4f",
            "videos/observation.images.wrist/chunk-000/file-000.mp4": "c798a7397ed2bcf534173357c3acf552d656b248ceeff60a0bac63e98e5c47c0",
        },
        "glasses": {
            "data/chunk-000/file-000.parquet": "1a5ae56e7218c73c81701436ed0add03859ac5206e720687a38360499e38ee93",
            "meta/episodes/chunk-000/file-000.parquet": "cd8d307553cd3983bcb39e3f985db14301424fa5754f454d92d40c88e1669296",
            "videos/observation.images.wrist/chunk-000/file-000.mp4": "e9f7d10daa89c74f4fe00f231f4617457f89856a4d767fbeb57bb71b4f45bac6",
        },
        "tongs": {
            "data/chunk-000/file-000.parquet": "d6d8b3f78e9c4e080ab3745baeaeaa2f545a12141274532fbf01b150dc73d234",
            "meta/episodes/chunk-000/file-000.parquet": "602d02d6a923a2d36f6fefbe20297adbc9268615ead48218f2d926163857d08f",
            "videos/observation.images.wrist/chunk-000/file-000.mp4": "a28b23a820200502c345f4833d61f701856d5d7ae410b96f0f2e0285c2e0572a",
        },
        "photo": {
            "data/chunk-000/file-000.parquet": "31753d0371cae25bbc40c4328b306c172f608a30d38369b05cf7392e059cb734",
            "meta/episodes/chunk-000/file-000.parquet": "8200d0112185ae394d21ad8273162b664fef923dbe1e87cc40562e8732c664dd",
            "videos/observation.images.wrist_left/chunk-000/file-000.mp4": "ae727a20de2c75e825c668abc05623ddd37db521b79f1363252446efb423e49c",
            "videos/observation.images.wrist_right/chunk-000/file-000.mp4": "abbfc7c9c410c7fef24dd3563ab45e2cb9b70b5eb114a1302d56f8e69c277c0f",
        },
        "hanoi": {
            "data/chunk-000/file-000.parquet": "43c380f190693fd8da811d94a95627110cbbf8535178b40a971c2e7a3255f965",
            "meta/episodes/chunk-000/file-000.parquet": "6fe1afde2c05c064e910b1c315b20b57d6a14cfd8ef5be837fa4cf900185a518",
            "videos/observation.images.wrist_left/chunk-000/file-000.mp4": "4aac486916108c0c8deac53e6604be063996d86fbb0de2cbfad0755bb8932801",
            "videos/observation.images.wrist_right/chunk-000/file-000.mp4": "20730283f330c2fcf55f1eceb7fb13020c93e7c84bd32ceecbf694bce7bb9df2",
        },
    }
)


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
    original = demo[0].copy() if task in EXTRA_TASKS else None
    model = builder.fit(*demo, default_calibration(task))
    if original is not None:
        model["demonstration"] = original
        model["episode"] = builder.EPISODE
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
        default=list(DEFAULT_TASKS),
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
