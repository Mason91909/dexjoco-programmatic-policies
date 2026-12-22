"""Summarize the 11 source-environment tasks and the separate diagnostic cohorts."""

import csv
import json
from collections import Counter
from pathlib import Path

from zero_setup.paired import SEEDS, check
from zero_setup.sim import EXTRA_TASKS, MAIN_TASKS, TASKS
from zero_setup.summary import validate

ROOT = Path(__file__).resolve().parents[1] / "results"
EXTRA = ROOT / "additional"


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def total(rows, key):
    return sum(int(r[key]) for r in rows)


def verify_seeds(rows, expected):
    if sorted(int(r["seed"]) for r in rows) != list(expected):
        raise ValueError("Missing, unexpected or duplicate episode")


def suite():
    original = read(ROOT / "source-main.csv")
    validate(original)
    added = read(EXTRA / "pairs.csv")
    check(added, json.loads((EXTRA / "builds.json").read_text()))
    wins = {}
    for k in TASKS:
        new = k in EXTRA_TASKS
        rows = [r for r in (added if new else original) if r["task"] == k]
        verify_seeds(rows, SEEDS)
        if k == "mouse" and any(r["mouse_mode"] != "push" for r in rows):
            raise ValueError("The original mouse baseline is push")
        wins[k] = total(rows, "policy_success" if new else "success")
        print(f"{k:10} {wins[k]:3d}/{len(rows)} = {wins[k] / len(rows):.1%}")
    for name, tasks in [("Original", MAIN_TASKS), ("Added", EXTRA_TASKS), ("All", TASKS)]:
        n = len(tasks) * len(SEEDS)
        count = sum(wins[k] for k in tasks)
        print(f"{name} programs: {count}/{n} = {count / n:.2%}")
    print(f"Added replay: {total(added, 'replay_success')}/{len(added)}")
    print(f"Identical first view: {total(added, 'same_first_rgb')}/{len(added)}")


def audits():
    glasses = read(EXTRA / "glasses-audit.csv")
    verify_seeds(glasses, range(99700, 99740))
    print("Glasses:", dict(Counter(r["outcome"] for r in glasses)))
    for key in ("folded_ever", "inside_ever", "simultaneous_ever", "native"):
        print(f"  {key}: {total(glasses, key)}/{len(glasses)}")
    audit = read(EXTRA / "tongs-audit.csv")
    verify_seeds(audit, range(99700, 99730))
    timing = read(EXTRA / "tongs-timing.csv")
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
