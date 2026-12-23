"""Guard the public task tables and links against drift as the suite evolves."""

import re
from pathlib import Path

import pytest

from scripts import scorecard

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["README.md", "README.zh-CN.md"])
def test_readme_matches_released_trials(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.startswith("| [")]
    rows = scorecard.verify()
    assert len(lines) == len(rows)
    for line, row in zip(lines, rows, strict=True):
        link, arms, _, count, rate = [x.strip() for x in line.strip("|").split("|")]
        assert link.endswith(f"(zero_setup/{row['task']}.py)")
        assert int(arms) == row["arms"]
        assert count == f"{row['successes']}/{row['n']}"
        assert rate == f"{row['success_pct']}%"
    total = sum(row["n"] for row in rows)
    wins = sum(row["successes"] for row in rows)
    assert f"{wins:,}" in text and f"{total:,}" in text and f"{wins / total:.1%}" in text


def test_local_documentation_links():
    paths = [*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md"), *(ROOT / "results").rglob("*.md")]
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert text.count("```") % 2 == 0, path
        for link in re.findall(r"\]\(([^ )]+)\)", text):
            if link.startswith(("https://", "http://", "#")):
                continue
            target = (path.parent / link.split("#", 1)[0]).resolve()
            assert target.is_relative_to(ROOT) and target.exists(), (path, link)
