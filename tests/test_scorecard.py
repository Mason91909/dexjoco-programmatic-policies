"""Check the released scorecard and the shared formatter for new runs."""

import pytest

from scripts import scorecard


def test_released_scorecard():
    rows = scorecard.verify()
    assert [r["task"] for r in rows] == list(scorecard.ORDER)
    assert [r["arms"] for r in rows] == [1] * 6 + [2] * 5
    assert {r["n"] for r in rows} == {200}
    assert rows[0]["successes"] == 176
    assert sum(r["successes"] for r in rows) == 1641
    paired = [r for r in rows if r["replay_n"]]
    assert len(paired) == 7
    assert sum(r["replay_successes"] for r in paired) == 314
    for r in paired:
        assert r["successes"] - r["replay_successes"] == r["gains"] - r["losses"]


def test_edited_export_fails_verification(tmp_path, monkeypatch):
    monkeypatch.setattr(scorecard, "published", lambda results: [{"successes": 1}])
    (tmp_path / "scorecard.csv").write_text("successes\n0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="differs"):
        scorecard.verify(tmp_path)


def test_missing_control_and_zero_are_distinct():
    rows = [{"task": task, "seed": 5, "success": 1} for task in scorecard.ORDER]
    rows[-1]["replay_success"] = 0
    summary = scorecard.summarize(rows)
    assert summary[0]["replay_pct"] == ""
    assert summary[-1]["replay_pct"] == "0.0"
    assert summary[-1]["gains"] == 1


def test_require_distinct_complete_pairs():
    rows = [{"task": k, "seed": s, "success": 1} for k in scorecard.ORDER for s in (5, 6)]
    with pytest.raises(ValueError, match="duplicate"):
        scorecard.summarize(rows + [rows[0]])
    with pytest.raises(ValueError, match="unmatched"):
        scorecard.summarize(rows[:-1])
    rows[-1]["replay_success"] = 1
    with pytest.raises(ValueError, match="Incomplete replay"):
        scorecard.summarize(rows)
