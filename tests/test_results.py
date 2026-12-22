"""Regression checks for the released records and the two evaluation protocols."""

import csv
import json
from pathlib import Path

import pytest

from zero_setup.evaluate import digest
from zero_setup.summary import FIELDS, describe, validate

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read(label):
    with (RESULTS / f"{label}.csv").open(newline="") as log:
        reader = csv.DictReader(log)
        assert tuple(reader.fieldnames) == FIELDS
        return list(reader)


@pytest.mark.parametrize("protocol", ["main", "mouse"])
@pytest.mark.parametrize("prefix", ["", "source-"])
def test_published_records(prefix, protocol):
    rows = read(prefix + protocol)
    builds = json.loads((RESULTS / "builds.json").read_text())
    validate(rows, protocol)
    for r in rows:
        assert r["version"] == digest(builds[r["version"]])
        assert r["unstable"] == "0"
    with pytest.raises(ValueError, match="Missing or extra"):
        validate(rows[:-1], protocol)
    with pytest.raises(ValueError, match="Duplicate"):
        validate(rows + [rows[0]], protocol)


def test_matched_seed_comparison():
    rows = read("mouse")
    for mode, native, press, release in (("push", 90, 4, 0), ("click", 96, 92, 44)):
        group = [r for r in rows if r["mouse_mode"] == mode]
        assert sum(int(r["success"]) for r in group) == native
        assert sum(int(r["stable_pad_rising_edge"]) for r in group) == press
        assert sum(int(r["ordered_click"]) for r in group) == release
    with pytest.raises(ValueError, match="pair"):
        describe(rows[:-1])


def test_inconsistent_outcomes_fail():
    rows = read("mouse")
    for fault in (
        {"success": 1, "unstable": 1},
        {"ordered_click": 1, "stable_pad_rising_edge": 0},
        {"ordered_click": 0, "ordered_release_first": 100},
        {"steps": 1201},
        {"pressed_at_end": 2},
    ):
        with pytest.raises(ValueError):
            validate([{**rows[0], **fault}] + rows[1:], "mouse")
