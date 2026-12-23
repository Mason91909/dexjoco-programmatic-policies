"""Verify or rebuild the native-success table for the eleven DexJoCo policies."""

import argparse
import csv
import io
import json
from pathlib import Path

from zero_setup.evaluate import digest
from zero_setup.paired import check
from zero_setup.sim import TASKS
from zero_setup.summary import validate

RESULTS = Path(__file__).resolve().parents[1] / "results"
ORDER = (
    "mouse",
    "hammer",
    "water",
    "bucket",
    "glasses",
    "tongs",
    "microwave",
    "assembly",
    "ipad",
    "photo",
    "hanoi",
)


def summarize(rows):
    """Count one policy trial per task/seed and optional matched demonstration replays."""
    grouped = {k: {} for k in ORDER}
    for r in rows:
        task, seed = r["task"], int(r["seed"])
        if task not in grouped or seed in grouped[task]:
            raise ValueError(f"Unknown task or duplicate trial: {task}, {seed}")
        win, replay = r["success"], r.get("replay_success")
        if win not in (0, 1, "0", "1") or replay not in (None, "", 0, 1, "0", "1"):
            raise ValueError(f"Invalid outcome: {task}, {seed}")
        grouped[task][seed] = int(win), None if replay in ("", None) else int(replay)

    summary = []
    seeds = grouped[ORDER[0]].keys()
    for key, trials in grouped.items():
        if not trials or trials.keys() != seeds:
            raise ValueError(f"Missing or unmatched policy seeds for {key}")
        n = len(trials)
        wins = sum(w for w, _ in trials.values())
        pairs = [(w, r) for w, r in trials.values() if r is not None]
        if pairs and len(pairs) != n:
            raise ValueError(f"Incomplete replay control for {key}")
        replay_wins = sum(r for _, r in pairs)
        summary.append(
            {
                "task": key,
                "env": TASKS[key].name,
                "arms": len(TASKS[key].wrists),
                "n": n,
                "successes": wins,
                "success_pct": f"{100 * wins / n:.1f}",
                "replay_n": n if pairs else "",
                "replay_successes": replay_wins if pairs else "",
                "replay_pct": f"{100 * replay_wins / n:.1f}" if pairs else "",
                "gains": sum(w > r for w, r in pairs) if pairs else "",
                "losses": sum(w < r for w, r in pairs) if pairs else "",
            }
        )
    return summary


def to_csv(summary):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=summary[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(summary)
    return stream.getvalue()


def published(results=RESULTS):
    """Validate each archived format before combining native outcomes."""
    with (results / "source-main.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    validate(rows, "main")
    builds = json.loads((results / "builds.json").read_text(encoding="utf-8"))
    for version in {r["version"] for r in rows}:
        if version not in builds or digest(builds[version]) != version:
            raise ValueError("Invalid build in source-main.csv")

    folder = results / "controls"
    with (folder / "pairs.csv").open(newline="", encoding="utf-8") as f:
        paired = list(csv.DictReader(f))
    check(paired, json.loads((folder / "builds.json").read_text(encoding="utf-8")))
    # Check every available field against its original source record, including failures.
    with (results / "episodes.csv").open(newline="", encoding="utf-8") as f:
        episodes = list(csv.DictReader(f))
    validate(episodes)
    confirmed = {(r["task"], r["seed"]): r for r in rows}
    reference = {(r["task"], r["seed"]): r for r in paired}
    if len(episodes) != len(confirmed) + len(reference):
        raise ValueError("Unexpected number of policy episodes")
    for row in episodes:
        key = row["task"], row["seed"]
        if key in confirmed:
            if row != confirmed[key]:
                raise ValueError(f"Episode differs from source record: {key}")
        elif key in reference:
            r = reference[key]
            for field, value in r.items():
                if (field.startswith("policy_") or field == "initial_state_sha256") and row[
                    field.removeprefix("policy_")
                ] != value:
                    raise ValueError(f"Episode differs from paired record: {key}, {field}")
            row["replay_success"] = r["replay_success"]
        else:
            raise ValueError(f"Unexpected episode: {key}")
    return summarize(episodes)


def verify(results=RESULTS):
    """Recompute the scorecard and reject a stale or edited export."""
    rows = published(results)
    if (results / "scorecard.csv").read_text(encoding="utf-8") != to_csv(rows):
        raise ValueError("scorecard.csv differs from the released trials")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate results/scorecard.csv")
    if parser.parse_args().write:
        (RESULTS / "scorecard.csv").write_text(to_csv(published()), encoding="utf-8")
    rows = verify()
    print(to_csv(rows), end="")
    wins = sum(r["successes"] for r in rows)
    n = sum(r["n"] for r in rows)
    print(f"Native success: {wins}/{n} ({wins / n:.1%})")


if __name__ == "__main__":
    main()
