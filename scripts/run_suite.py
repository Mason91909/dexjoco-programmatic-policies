"""Build the demonstration templates and evaluate all eleven DexJoCo policies."""

import argparse
import csv
import os
from pathlib import Path

from zero_setup import evaluate, paired, prepare, summary
from zero_setup.sim import EXTRA_TASKS as REPLAY_TASKS

from . import scorecard


def export_episodes(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary.FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def policy_rows(directory, seeds):
    rows = summary.read_runs([directory])
    summary.validate(rows)
    expected = {(k, s, "push" if k == "mouse" else None) for k in scorecard.ORDER for s in seeds}
    if {(r["task"], r["seed"], r["mouse_mode"]) for r in rows} != expected:
        raise ValueError(
            "Unexpected task, seed or mode in policy logs. Check the output directory."
        )
    return rows


def evaluate_block(tasks, directory, start, count, workers, *options):
    evaluate.main(
        [
            "--tasks",
            *tasks,
            "--start",
            str(start),
            "--count",
            str(count),
            "--workers",
            str(workers),
            "--output",
            str(directory),
            *options,
        ]
    )


def controls(root, workers):
    """Reuse the suite policies for replay pairs. The tap check uses its own seeds."""
    folder = root / "controls"
    for start in (99000, 99300):
        evaluate_block(REPLAY_TASKS, folder / "replay", start, 100, workers, "--replay")
    pairs = paired.export(folder, folder, policy_runs=root / "policy")
    paired.report(pairs)
    for mode in ("push", "click"):
        evaluate_block(["mouse"], folder / mode, 99500, 100, workers, "--mouse-mode", mode)
    taps = summary.read_runs([folder / "push", folder / "click"])
    summary.validate(taps, "mouse")
    summary.describe(taps)
    export_episodes(folder / "mouse.csv", taps)
    return {(p["task"], p["seed"]): p["replay_success"] for p in pairs}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, help="Run directory (runs/reproduction)")
    parser.add_argument("--workers", type=int, default=os.environ.get("WORKERS", "2"))
    setup = parser.add_mutually_exclusive_group()
    setup.add_argument("--data", type=Path, help="Build from a local rand_full dataset")
    setup.add_argument("--skip-prepare", action="store_true", help="Reuse existing templates")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="Build templates and exit")
    mode.add_argument("--smoke", action="store_true", help="One scene per task in runs/smoke-suite")
    mode.add_argument("--controls", action="store_true", help="Also run replay and tap controls")
    args = parser.parse_args(argv)
    root = args.output or Path("runs/smoke-suite" if args.smoke else "runs/reproduction")
    if args.workers < 1:
        parser.error("Workers must be positive")
    if args.prepare_only and args.skip_prepare:
        parser.error("Cannot combine --prepare-only and --skip-prepare")
    if root.resolve().is_relative_to(scorecard.RESULTS):
        parser.error("Choose a run directory outside the published results")
    if not args.skip_prepare:
        data = ["--data", str(args.data)] if args.data else []
        prepare.main(["--tasks", *scorecard.ORDER, *data])
    if args.prepare_only:
        return

    for start in (99000,) if args.smoke else (99000, 99300):
        evaluate_block(
            scorecard.ORDER, root / "policy", start, 1 if args.smoke else 100, args.workers
        )
    rows = policy_rows(root / "policy", (99000,) if args.smoke else paired.SEEDS)
    export_episodes(root / "episodes.csv", rows)
    if args.controls:
        replay = controls(root, args.workers)
        for row in rows:
            row["replay_success"] = replay.get((row["task"], row["seed"]))
    table = scorecard.to_csv(scorecard.summarize(rows))
    (root / "scorecard.csv").write_text(table, encoding="utf-8")
    print(table, end="")
    print(f"Saved {len(rows)} policy episodes and scorecard to {root}")


if __name__ == "__main__":
    main()
