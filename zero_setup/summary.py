"""Validate episode records and report benchmark and semantic success separately."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from .evaluate import digest
from .sim import MAIN_TASKS, TASKS

FIELDS = (
    "task",
    "seed",
    "mouse_mode",
    "success",
    "unstable",
    "steps",
    "held_from",
    "max_xyz_step_m",
    "mouse_on_pad_first",
    "pressed_first",
    "pressed_on_pad_first",
    "held_before_entry_press",
    "stable_pad_rising_edge",
    "ordered_click",
    "ordered_release_first",
    "pressed_at_end",
    "peg_bottom_contact_first",
    "first_rgb_sha256",
    "actions_sha256",
    "initial_state_sha256",
    "version",
)


def read_runs(roots):
    """Combine logs without silently deduplicating or mixing controller builds."""
    versions = {}
    rows = []
    for root in roots:
        paths = sorted(root.glob("*/*.json"))
        if not paths:
            raise ValueError(f"No episode records in {root}")
        for path in paths:
            r = json.loads(path.read_text())
            if r.pop("record_sha256") != digest(r) or digest(r["provenance"]) != r["version"]:
                raise ValueError(f"Record checksum mismatch: {path}")
            k = r["task"]
            if (
                path.parent.name != k
                or path.stem != str(r["seed"])
                or r["env"] != TASKS[k].name
                or r["regime"] != "rand_full"
            ):
                raise ValueError(f"Inconsistent record: {path}")
            key = (k, r["mouse_mode"])
            if versions.setdefault(key, r["version"]) != r["version"]:
                raise ValueError(f"Mixed builds for {key}")
            row = {**r, **r["diagnostics"], "first_rgb_sha256": r["rgb"][0][2]}
            rows.append(
                {f: int(row[f]) if type(row.get(f)) is bool else row.get(f) for f in FIELDS}
            )
    return rows


def validate(rows, protocol=None):
    if not rows:
        raise ValueError("No episodes")
    groups = defaultdict(set)
    versions = {}
    for r in rows:
        k = r["task"]
        key = (k, r["mouse_mode"] or "")
        s = int(r["seed"])
        if k not in TASKS or key[1] not in (("push", "click") if k == "mouse" else ("",)):
            raise ValueError(f"Unknown task or mode: {key}")
        if s in groups[key] or versions.setdefault(key, r["version"]) != r["version"]:
            raise ValueError(f"Duplicate seed or mixed versions for {key}, seed {s}")
        if (
            int(r["success"]) not in (0, 1)
            or int(r["unstable"]) not in (0, 1)
            or (int(r["unstable"]) and int(r["success"]))
        ):
            raise ValueError("Invalid outcome")
        if not 0 < int(r["steps"]) <= TASKS[k].limit:
            raise ValueError("Invalid horizon")
        if k == "mouse":
            if any(
                int(r[f]) not in (0, 1)
                for f in (
                    "ordered_click",
                    "stable_pad_rising_edge",
                    "held_before_entry_press",
                    "pressed_at_end",
                )
            ):
                raise ValueError("Invalid mouse event")
            if int(r["ordered_click"]) and not int(r["stable_pad_rising_edge"]):
                raise ValueError("Click without press")
            if bool(int(r["ordered_click"])) != bool(r["ordered_release_first"]):
                raise ValueError("Inconsistent release time")
        groups[key].add(s)
    if protocol == "main":
        expected = {
            (k, "push" if k == "mouse" else ""): set(range(99000, 99100)) | set(range(99300, 99400))
            for k in MAIN_TASKS
        }
    elif protocol == "mouse":
        expected = {("mouse", mode): set(range(99500, 99600)) for mode in ("push", "click")}
    else:
        return
    if groups != expected:
        raise ValueError(f"Missing or extra seeds / modes in {protocol} evaluation")


def describe(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["task"], r["mouse_mode"] or "-")].append(r)
    for (task, mode), group in sorted(grouped.items()):

        def total(field, subset=group):
            return sum(int(row[field]) for row in subset)

        count = len(group)
        hits = total("success")
        steps = median(float(row["max_xyz_step_m"]) for row in group)
        print(
            f"{task:10} {mode:6} {hits}/{count} ({100 * hits / count:.1f}%)  "
            f"unstable={total('unstable')}  median peak command step={steps * 1000:.1f} mm"
        )
        if task == "mouse":
            print(
                f"  Held before first press on pad: {total('held_before_entry_press')}  "
                f"New press on pad: {total('stable_pad_rising_edge')}  "
                f"Press then release on pad: {total('ordered_click')}"
            )
        batches = sorted({int(r["seed"]) // 100 for r in group})
        if len(batches) > 1:
            for batch in batches:
                part = [r for r in group if int(r["seed"]) // 100 == batch]
                print(f"  {batch}xx: {total('success', part)}/{len(part)}")
    if ("mouse", "click") in grouped and ("mouse", "push") in grouped:
        pair = [{int(r["seed"]): r for r in grouped["mouse", mode]} for mode in ("push", "click")]
        keys = pair[0].keys() & pair[1].keys()
        if (
            not keys
            or pair[0].keys() != pair[1].keys()
            or any(
                pair[0][k]["initial_state_sha256"] != pair[1][k]["initial_state_sha256"]
                for k in keys
            )
        ):
            raise ValueError("Cannot pair initial robot states")
        same = sum(pair[0][k]["first_rgb_sha256"] == pair[1][k]["first_rgb_sha256"] for k in keys)
        print(f"  Identical first wrist image: {same}/{len(keys)} pairs")
        for field in ["success", "ordered_click"]:
            changes = [int(pair[1][k][field]) - int(pair[0][k][field]) for k in keys]
            print(
                f"  Paired {field}: {changes.count(1)} gains, {changes.count(-1)} losses ({len(keys)} seeds)"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, help="One or more run directories")
    parser.add_argument("--protocol", choices=["main", "mouse"], help="Check the full seed list")
    parser.add_argument("--csv", type=Path, help="Export the selected episodes")
    parser.add_argument(
        "--source", action="store_true", help="Read the source-checkout repeat CSVs"
    )
    args = parser.parse_args()
    if args.source and args.runs:
        parser.error("--source selects published CSVs only")
    if args.runs:
        rows = read_runs(args.runs)
        validate(rows, args.protocol)
        describe(rows)
        if args.csv:
            args.csv.parent.mkdir(exist_ok=True, parents=True)
            with args.csv.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
    else:
        if args.csv:
            parser.error("--csv needs --runs")
        for label in [args.protocol] if args.protocol else ["main", "mouse"]:
            prefix = "source-" if args.source else ""
            with Path("results", f"{prefix}{label}.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            validate(rows, label)
            describe(rows)


if __name__ == "__main__":
    main()
