"""Summarize the 11 source-environment tasks and the separate diagnostic cohorts."""

import csv
from collections import Counter

from .scorecard import RESULTS as ROOT
from .scorecard import verify

CONTROLS = ROOT / "controls"


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def total(rows, key):
    return sum(int(r[key]) for r in rows)


def verify_seeds(rows, expected):
    if sorted(int(r["seed"]) for r in rows) != list(expected):
        raise ValueError("Missing, unexpected or duplicate episode")


def suite():
    rows = verify()
    for row in rows:
        print(f"{row['task']:10} {row['successes']:3}/{row['n']} = {row['success_pct']}%")
    count = total(rows, "successes")
    n = total(rows, "n")
    print(f"All policies: {count}/{n} = {count / n:.2%}")
    paired = [r for r in rows if r["replay_n"]]
    print(
        f"Matched controls: {total(paired, 'successes')} policy successes "
        f"vs {total(paired, 'replay_successes')} replay successes "
        f"on {total(paired, 'replay_n')} seed pairs"
    )


def audits():
    glasses = read(CONTROLS / "glasses-audit.csv")
    verify_seeds(glasses, range(99700, 99740))
    print("Glasses:", dict(Counter(r["outcome"] for r in glasses)))
    for key in ("folded_ever", "inside_ever", "simultaneous_ever", "native"):
        print(f"  {key}: {total(glasses, key)}/{len(glasses)}")
    audit = read(CONTROLS / "tongs-audit.csv")
    verify_seeds(audit, range(99700, 99730))
    timing = read(CONTROLS / "tongs-timing.csv")
    variants = {
        name: [r for r in timing if r["variant"] == name] for name in ("original", "retimed")
    }
    if len(timing) != 60:
        raise ValueError("Expected 30 pairs")
    for rows in variants.values():
        verify_seeds(rows, range(99800, 99830))
    for key in ("initial_state_sha256", "first_95_native_actions_sha256"):
        if len({(r["seed"], r[key]) for r in timing}) != 30:
            raise ValueError(f"Unmatched timing control: {key}")
    for r in glasses + audit + timing:
        if int(r["unstable"]) or r["native"] != r["native_reconstructed"]:
            raise ValueError("Inconsistent native audit")
    for name, rows in {"audit": audit, **variants}.items():
        for r in rows:
            passed = int(r["native"]) and int(r["final_lift_cycles"]) >= 3
            if int(r["strict"]) != int(passed):
                raise ValueError("Inconsistent lifted cycle score")
        print(
            f"Tongs {name}, n={len(rows)}: native={total(rows, 'native')}, "
            f"strict={total(rows, 'strict')}"
        )


if __name__ == "__main__":
    suite()
    audits()
