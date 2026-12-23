"""Exercise the suite coordinator without a simulator or demonstration downloads."""

import csv
import json

import pytest

from scripts import run_suite, scorecard
from zero_setup import paired, summary
from zero_setup.evaluate import digest
from zero_setup.sim import TASKS


def test_prepare_from_local_data_only(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(run_suite.prepare, "main", calls.append)
    monkeypatch.setattr(run_suite, "evaluate_block", lambda *a: pytest.fail("unexpected run"))
    run_suite.main(["--prepare-only", "--data", str(tmp_path)])
    assert calls == [["--tasks", *scorecard.ORDER, "--data", str(tmp_path)]]
    assert set(scorecard.ORDER) == set(TASKS)


def record(directory, task, mode="policy"):
    # One valid seed per task suffices for both the smoke and replay checks.
    build = {"variant": mode, "files": {f"models/{task}.npz": "demo"}}
    row = {
        "task": task,
        "env": TASKS[task].name,
        "seed": 99000,
        "regime": "rand_full",
        "mouse_mode": "push" if task == "mouse" else None,
        "success": mode == "policy",
        "unstable": False,
        "steps": 120,
        "diagnostics": {
            "ordered_click": False,
            "stable_pad_rising_edge": False,
            "held_before_entry_press": False,
            "pressed_at_end": False,
        },
        "rgb": [[0, "wrist", "image"]],
        "provenance": build,
        "initial_state_sha256": "robot",
        "version": digest(build),
    }
    row["record_sha256"] = digest(row)
    (directory / task).mkdir(parents=True, exist_ok=True)
    (directory / task / "99000.json").write_text(json.dumps(row))


def test_smoke_and_replay_share_policy_records(tmp_path, monkeypatch):
    invocations = []
    monkeypatch.setattr(run_suite.evaluate, "main", invocations.append)
    for task in TASKS:
        record(tmp_path / "policy", task)
    run_suite.main([str(tmp_path), "--smoke", "--skip-prepare", "--workers", "1"])
    assert invocations == [
        [
            "--tasks",
            *scorecard.ORDER,
            "--start",
            "99000",
            "--count",
            "1",
            "--workers",
            "1",
            "--output",
            str(tmp_path / "policy"),
        ]
    ]
    with (tmp_path / "episodes.csv").open(newline="") as stream:
        data = list(csv.DictReader(stream))
    assert len(data) == 11
    assert [r["mouse_mode"] for r in data if r["task"] == "mouse"] == ["push"]
    with (tmp_path / "scorecard.csv").open(newline="") as stream:
        scores = list(csv.DictReader(stream))
    assert len(scores) == 11 and all(r["replay_pct"] == "" for r in scores)
    with pytest.raises(ValueError, match="seed"):
        run_suite.policy_rows(tmp_path / "policy", paired.SEEDS)

    monkeypatch.setattr(paired, "SEEDS", (99000,))
    folder = tmp_path / "controls"
    for task in run_suite.REPLAY_TASKS:
        record(folder / "replay", task, "replay")
    pairs = paired.export(folder, folder, policy_runs=tmp_path / "policy")
    assert len(pairs) == 7
    assert all(r["policy_success"] == 1 and r["replay_success"] == 0 for r in pairs)


def test_all_controls_keep_distinct_seed_ranges(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(run_suite, "evaluate_block", lambda *args: calls.append(args))
    monkeypatch.setattr(run_suite, "policy_rows", lambda path, seeds: [])
    monkeypatch.setattr(paired, "export", lambda *a, **kw: [])
    monkeypatch.setattr(summary, "read_runs", lambda *a: [])
    monkeypatch.setattr(summary, "validate", lambda *a: None)
    monkeypatch.setattr(scorecard, "summarize", lambda rows: [{"task": "stub"}])
    ctrl = tmp_path / "controls"
    ctrl.mkdir()
    run_suite.main(["--skip-prepare", "--controls", "--workers", "2", str(tmp_path)])
    assert calls == [
        (scorecard.ORDER, tmp_path / "policy", 99000, 100, 2),
        (scorecard.ORDER, tmp_path / "policy", 99300, 100, 2),
        (run_suite.REPLAY_TASKS, ctrl / "replay", 99000, 100, 2, "--replay"),
        (run_suite.REPLAY_TASKS, ctrl / "replay", 99300, 100, 2, "--replay"),
        (["mouse"], ctrl / "push", 99500, 100, 2, "--mouse-mode", "push"),
        (["mouse"], ctrl / "click", 99500, 100, 2, "--mouse-mode", "click"),
    ]


@pytest.mark.parametrize(
    "args", [["--smoke", "--controls"], [str(scorecard.RESULTS)], ["--workers", "0"]]
)
def test_refuse_mixed_or_published_outputs(args):
    with pytest.raises(SystemExit) as exc:
        run_suite.main(args)
    assert exc.value.code == 2
