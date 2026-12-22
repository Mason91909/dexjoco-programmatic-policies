"""Test template preparation with temporary inputs and no network or simulator."""

import hashlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from zero_setup import controller, fit_assembly, fit_hammer, fit_microwave, prepare


def test_pinned_tasks_and_views():
    specs = {
        "hammer": (fit_hammer, 5, 6),
        "microwave": (fit_microwave, 32, 112),
        "assembly": (fit_assembly, 62, 12),
    }
    for task, (builder, episode, frame_count) in specs.items():
        views = builder.REQUIRED_FRAMES
        assert builder.EPISODE == episode
        assert tuple(views) == controller.WRISTS[task]
        assert sum(map(len, views.values())) == frame_count
        files = prepare.SHARDS[task]
        assert {prepare.META, prepare.DATA} <= files.keys()
        assert len(files) == 2 + len(views)
        for name in views:
            assert any(path.startswith(f"videos/observation.images.{name}/") for path in files)


def test_download_limited_to_requested_task(tmp_path, monkeypatch):
    calls = []
    shard = tmp_path / "fake"
    shard.write_bytes(b"demo")

    def download(**kwargs):
        calls.append(kwargs)
        return shard

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    digest = hashlib.sha256(b"demo").hexdigest()
    files = dict.fromkeys(prepare.SHARDS["microwave"], digest)
    monkeypatch.setitem(prepare.SHARDS, "microwave", files)
    assert prepare.source_files("microwave", cache_dir=tmp_path) == dict.fromkeys(files, shard)
    assert calls == [
        {
            "repo_id": prepare.DATASET,
            "repo_type": "dataset",
            "filename": f"{prepare.FOLDER}/bimanual_microwave_cook/{name}",
            "revision": prepare.REVISION,
            "cache_dir": tmp_path,
        }
        for name in files
    ]


def test_local_data_errors_never_download(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(FileNotFoundError, match="--data"):
        prepare.source_files("hammer", data=tmp_path)
    root = tmp_path / prepare.FOLDER
    path = root / "hammer_nail" / prepare.META
    path.parent.mkdir(parents=True)
    path.write_bytes(b"partial")
    for directory in (root, tmp_path):
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            prepare.source_files("hammer", data=directory)


def test_mouse_requires_no_data(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    prepare.main(["--tasks", "mouse", "--output", str(tmp_path)])
    assert "no template required" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_template_roundtrip_and_interrupted_rebuild(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    pytest.importorskip("av")
    monkeypatch.setenv("DEXJOCO_POLICY_MODELS", str(tmp_path / "models"))
    monkeypatch.setattr(prepare, "source_files", lambda *args: {})
    monkeypatch.setattr(prepare, "load_demo", lambda *args: (None, None, {}))
    monkeypatch.setattr(fit_hammer, "fit", lambda *args: {"episode": 5})
    target = prepare.prepare("hammer")
    assert target == tmp_path / "models" / "hammer.npz"
    assert controller.read_model("hammer")["episode"] == 5
    assert prepare.prepare("hammer", output=tmp_path) == tmp_path / "hammer.npz"

    def fail(*args, **kwargs):
        raise OSError("out of space")

    monkeypatch.setattr(np, "savez_compressed", fail)
    with pytest.raises(OSError, match="out of space"):
        prepare.prepare("hammer")
    assert controller.read_model("hammer")["episode"] == 5


def test_episode_filtering_sort_and_video_offset(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    av = pytest.importorskip("av")
    key = "videos/observation.images.wrist"
    video = tmp_path / "example.avi"
    # Lossless RGB levels allow detection of one-frame and channel-order errors.
    with av.open(str(video), "w") as out:
        stream = out.add_stream("ffv1", rate=10)
        stream.width = stream.height = 32
        stream.pix_fmt = "bgr0"
        for i in range(6):
            rgb = np.full((32, 32, 3), [i, 10, 100], np.uint8)
            out.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
        out.mux(stream.encode())

    meta = pa.table(
        {
            "episode_index": [5, 6],
            "length": [2, 1],
            key + "/chunk_index": [0, 0],
            key + "/file_index": [1, 1],
            key + "/from_timestamp": [0.3, 0.5],
        }
    )
    data = pa.table(
        {
            "episode_index": [5, 6, 5],
            "frame_index": [1, 0, 0],
            "action": [[i] * 22 for i in (1, 9, 0)],
            "observation.state": [[i] * 23 for i in (3, 9, 2)],
        }
    )
    paths = {
        prepare.META: tmp_path / "meta.parquet",
        prepare.DATA: tmp_path / "data.parquet",
        f"{key}/chunk-000/file-001.mp4": video,
    }
    pq.write_table(meta, paths[prepare.META])
    pq.write_table(data, paths[prepare.DATA])
    action, state, images = prepare.load_demo(paths, 5, {"wrist": (0, 1)})
    np.testing.assert_array_equal(action[:, 0], [0, 1])
    np.testing.assert_array_equal(state[:, 0], [2, 3])
    for i in (0, 1):
        np.testing.assert_array_equal(images["wrist"][i][0, 0], [3 + i, 10, 100])
    with pytest.raises(ValueError, match="Missing frames"):
        prepare.read_video(video, 0.3, (3,))
