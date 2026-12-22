"""Ensure that paired comparisons cannot replace the template in one arm."""

import pytest

from zero_setup import paired
from zero_setup.evaluate import digest


def make_data():
    versions = {}
    row = {"task": "water", "seed": 1}
    for mode in paired.MODES:
        provenance = {"variant": mode, "files": {"models/water.npz": "first"}}
        version = digest(provenance)
        versions[version] = provenance
        row[mode + "_version"] = version
        row[mode + "_success"] = 1
        row[mode + "_unstable"] = 0
        row[mode + "_steps"] = 271
    return [row, {**row, "seed": 2}], versions


def test_completion_and_unstable_rules(monkeypatch):
    monkeypatch.setattr(paired, "SEEDS", (1, 2))
    monkeypatch.setattr(paired, "EXTRA_TASKS", {"water": paired.EXTRA_TASKS["water"]})
    rows, versions = make_data()
    paired.check(rows, versions)
    with pytest.raises(ValueError, match="Incomplete"):
        paired.check(rows[1:], versions)
    with pytest.raises(ValueError, match="duplicate"):
        paired.check([rows[1]] * 2, versions)
    rows[1]["policy_unstable"] = 1
    with pytest.raises(ValueError, match="outcome"):
        paired.check(rows, versions)


def test_paired_template_and_variant_checks(monkeypatch):
    monkeypatch.setattr(paired, "SEEDS", (1, 2))
    monkeypatch.setattr(paired, "EXTRA_TASKS", {"water": paired.EXTRA_TASKS["water"]})
    rows, versions = make_data()
    other = {"variant": "replay", "files": {"models/water.npz": "different"}}
    versions[digest(other)] = other
    for row in rows:
        row["replay_version"] = digest(other)
    with pytest.raises(ValueError, match="template"):
        paired.check(rows, versions)
    rows[0]["replay_version"] = rows[0]["policy_version"]
    with pytest.raises(ValueError, match="Invalid build"):
        paired.check(rows, versions)
