"""Pair programmatic policies with their own unmodified human demonstrations."""

import argparse
import csv
import json
from pathlib import Path

from scipy.stats import binomtest

from .evaluate import digest
from .sim import EXTRA_TASKS
from .summary import read_runs, validate

SEEDS = (*range(99000, 99100), *range(99300, 99400))
MODES = ("replay", "policy")
FIELDS = (
    "task",
    "seed",
    "same_first_rgb",
    "initial_state_sha256",
    *(
        f"{mode}_{key}"
        for mode in MODES
        for key in (
            "success",
            "unstable",
            "steps",
            "held_from",
            "max_xyz_step_m",
            "actions_sha256",
            "version",
        )
    ),
)


def pair(root, *, policy_runs=None):
    """Pair replayable tasks, optionally reusing an entire policy suite."""
    records = {}
    builds = {}
    for mode in MODES:
        use_suite = mode == "policy" and policy_runs is not None
        directory = policy_runs if use_suite else root / mode
        rows = read_runs([directory])
        validate(rows)
        if use_suite:
            rows = [r for r in rows if r["task"] in EXTRA_TASKS]
        table = {(r["task"], r["seed"]): r for r in rows}
        if set(table) != {(task, seed) for task in EXTRA_TASKS for seed in SEEDS}:
            raise ValueError(f"Wrong task or seed set in {mode}")
        for task in EXTRA_TASKS:
            path = directory / task / f"{SEEDS[0]}.json"
            row = json.loads(path.read_text())
            if row["provenance"]["variant"] != mode:
                raise ValueError(f"Wrong variant in {path}")
            builds[row["version"]] = row["provenance"]
        records[mode] = table
    paired = []
    for k, seed in sorted(records["policy"]):
        a, b = (records[v][k, seed] for v in MODES)
        if a["initial_state_sha256"] != b["initial_state_sha256"]:
            raise ValueError("Mismatched initial robot state")
        result = {
            "task": k,
            "seed": seed,
            "initial_state_sha256": a["initial_state_sha256"],
            "same_first_rgb": int(a["first_rgb_sha256"] == b["first_rgb_sha256"]),
        }
        for v, r in zip(MODES, (a, b)):
            result.update(
                {v + "_" + key: value for key, value in r.items() if v + "_" + key in FIELDS}
            )
        paired.append(result)
    return paired, builds


def check(rows, builds):
    seen = set()
    versions = {}
    for r in rows:
        k, seed = r["task"], int(r["seed"])
        if (k, seed) in seen or k not in EXTRA_TASKS or seed not in SEEDS:
            raise ValueError("Unexpected or duplicate pair")
        seen.add((k, seed))
        for mode in MODES:
            ver = r[mode + "_version"]
            source = builds[ver]
            if digest(source) != ver or source["variant"] != mode:
                raise ValueError("Invalid build")
            if versions.setdefault((k, mode), ver) != ver:
                raise ValueError("Mixed builds")
            if f"models/{k}.npz" not in source["files"]:
                raise ValueError("Missing template digest")
            if not 0 < int(r[mode + "_steps"]) <= EXTRA_TASKS[k].limit:
                raise ValueError("Impossible episode length")
            if (int(r[mode + "_success"]), int(r[mode + "_unstable"])) not in {
                (0, 0),
                (0, 1),
                (1, 0),
            }:
                raise ValueError("Invalid outcome")
    if len(seen) != len(SEEDS) * len(EXTRA_TASKS):
        raise ValueError("Incomplete paired study")
    for k in EXTRA_TASKS:
        left, right = (
            {name: value for name, value in builds[versions[k, v]].items() if name != "variant"}
            for v in MODES
        )
        if left != right:
            raise ValueError(f"Code, template or runtime differ in {k}")


def report(rows):
    for k in EXTRA_TASKS:
        subset = [r for r in rows if r["task"] == k]
        replay, policy = ([int(r[v + "_success"]) for r in subset] for v in MODES)
        gains = sum(b > a for a, b in zip(replay, policy))
        losses = sum(b < a for a, b in zip(replay, policy))
        unstable = sum(int(r[v + "_unstable"]) for r in subset for v in MODES)
        p = binomtest(gains, gains + losses).pvalue if gains + losses else 1.0
        print(
            f"{k:9} n={len(subset)}  replay={sum(replay)}  policy={sum(policy)}  "
            f"gains={gains}  losses={losses}  exact p={p:.4g}  unstable={unstable}"
        )


def export(root, output, *, policy_runs=None):
    rows, builds = pair(root, policy_runs=policy_runs)
    check(rows, builds)
    output.mkdir(exist_ok=True, parents=True)
    with (output / "pairs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (output / "builds.json").write_text(
        json.dumps(builds, sort_keys=True, indent=2) + "\n"
    )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="Parent of policy/ and replay/ logs")
    parser.add_argument("--policy-runs", type=Path, help="Reuse a suite policy log directory")
    parser.add_argument("--output", type=Path, help="Destination for a new comparison")
    args = parser.parse_args()
    if args.runs:
        if not args.output:
            parser.error("Specify a separate --output directory for exported trials")
        rows = export(args.runs, args.output, policy_runs=args.policy_runs)
    else:
        if args.output or args.policy_runs:
            parser.error("--output and --policy-runs require --runs")
        folder = Path("results/controls")
        with (folder / "pairs.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        check(rows, json.loads((folder / "builds.json").read_text()))
    report(rows)


if __name__ == "__main__":
    main()
