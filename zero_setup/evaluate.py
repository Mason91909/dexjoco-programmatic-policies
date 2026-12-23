"""Evaluate wrist-only policies. Run `python -m zero_setup.evaluate --help`."""

import argparse
import json
import multiprocessing
import os
import platform
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

from .sim import EXTRA_TASKS, TASKS, evaluate_episode

PACKAGE = Path(__file__).resolve().parent


def digest(data):
    """Hash canonical JSON. A record checksum excludes record_sha256 itself."""
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(canonical.encode("utf-8")).hexdigest()


def provenance(key, mouse_mode="push", replay=False):
    """Identify the policy, evaluation code and runtime used for a resumable run."""
    import cv2

    from .controller import model_path

    files = {
        f: PACKAGE / f
        for f in (
            "__init__.py",
            "controller.py",
            "evaluate.py",
            "sim.py",
            "calibration.json",
            f"{key}.py",
        )
    }
    if key in EXTRA_TASKS:
        # Include any shared geometry used by the new policies in the signature.
        files["replay.py"] = PACKAGE / "replay.py"
        files[f"fit_{key}.py"] = PACKAGE / f"fit_{key}.py"
        files["prepare.py"] = PACKAGE / "prepare.py"
        if key in ("bucket", "glasses", "hanoi"):
            files["transfer.py"] = PACKAGE / "transfer.py"
        for name in ("assembly", "mouse", "microwave", "hammer"):
            files[f"{name}.py"] = PACKAGE / f"{name}.py"
    if key != "mouse":
        model = model_path(key)
        if not model.is_file():
            raise FileNotFoundError(
                f"Build the {key} model from its demonstration before evaluation"
            )
        files[f"models/{key}.npz"] = model
    elif mouse_mode == "click":
        files["click.py"] = PACKAGE / "click.py"
    return {
        **({"variant": "replay" if replay else "policy"} if key in EXTRA_TASKS else {}),
        "files": {f: sha256(p.read_bytes()).hexdigest() for f, p in files.items()},
        "mouse_mode": mouse_mode if key == "mouse" else None,
        "packages": {p: version(p) for p in ("numpy", "scipy", "gymnasium", "mujoco", "dexjoco")},
        "opencv": cv2.__version__,
        "python": platform.python_version(),
        "mujoco_gl": os.environ.get("MUJOCO_GL", "default"),
    }


def read_record(path, key, seed, signature, mouse_mode="push", replay=False):
    """Refuse incompatible or damaged records instead of silently reusing them."""
    row = json.loads(path.read_text(encoding="utf-8"))
    checksum = row.pop("record_sha256", None)
    if checksum != digest(row):
        raise ValueError(f"Invalid record checksum in {path}")
    if (
        (row["task"], row["env"], row["seed"]) != (key, TASKS[key].name, seed)
        or row["mouse_mode"] != (mouse_mode if key == "mouse" else None)
        or (
            key in EXTRA_TASKS
            and row["provenance"]["variant"] != ("replay" if replay else "policy")
        )
        or row["version"] != signature
        or digest(row["provenance"]) != signature
    ):
        raise ValueError(f"Run mismatch in {path}. Use a new --output directory.")
    row["record_sha256"] = checksum
    return row


def _write_record(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(row, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            out.write(payload)
            out.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def _run(job):
    path, key, seed, signature, mouse_mode, *options = job
    replay = bool(options and options[0])
    sources = provenance(key, mouse_mode, replay)
    if digest(sources) != signature:
        raise RuntimeError(f"Runtime or code changed while evaluating {key}")
    row = {
        "task": key,
        "env": TASKS[key].name,
        "seed": seed,
        "regime": "rand_full",
        "version": signature,
        "provenance": sources,
        "mouse_mode": sources["mouse_mode"],
        **evaluate_episode(key, seed, mouse_mode, replay=replay),
    }
    row["record_sha256"] = digest(row)
    _write_record(path, row)
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", choices=list(TASKS), nargs="+", default=["mouse"])
    parser.add_argument(
        "--mouse-mode",
        choices=["push", "click"],
        default="push",
        help="use a separate output directory when changing mouse modes",
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Use the raw demonstration for tasks with a replay control",
    )
    parser.add_argument("--start", type=int, default=99000, help="first environment seed")
    parser.add_argument("--count", type=int, default=1, help="episodes per task")
    parser.add_argument("--workers", type=int, default=1, help="concurrent isolated processes")
    parser.add_argument("--output", type=Path, default=Path("runs/smoke"))
    args = parser.parse_args(argv)
    if len(set(args.tasks)) != len(args.tasks):
        parser.error("each task must appear only once")
    if args.mouse_mode == "click" and args.tasks != ["mouse"]:
        parser.error("--mouse-mode click is only valid for --tasks mouse")
    if args.replay and any(key not in EXTRA_TASKS for key in args.tasks):
        parser.error("--replay requires a task with a raw demonstration: " + ", ".join(EXTRA_TASKS))
    if args.count < 1 or args.workers < 1:
        parser.error("--count and --workers must be positive")
    if args.start < 0 or args.start + args.count > 2**32:
        parser.error("seeds must be in [0, 2**32)")

    if platform.system() == "Linux":
        os.environ.setdefault("MUJOCO_GL", "egl")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    signatures = {key: digest(provenance(key, args.mouse_mode, args.replay)) for key in args.tasks}
    totals = {key: 0 for key in args.tasks}
    jobs = []
    for seed in range(args.start, args.start + args.count):
        for key in args.tasks:
            path = args.output / key / f"{seed}.json"
            job = (path, key, seed, signatures[key], args.mouse_mode, args.replay)
            if path.exists():
                totals[key] += read_record(*job)["success"]
            else:
                jobs.append(job)

    print(
        f"Verified {args.count * len(args.tasks) - len(jobs)} existing records. "
        f"Running {len(jobs)} new episodes.",
        flush=True,
    )
    if jobs:
        # A fresh process per scene avoids leaked graphics contexts or simulator RNG.
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(min(args.workers, len(jobs)), maxtasksperchild=1) as pool:
            for i, row in enumerate(pool.imap_unordered(_run, jobs), 1):
                totals[row["task"]] += row["success"]
                print(
                    f"{i}/{len(jobs)} {row['task']} seed={row['seed']} "
                    f"success={row['success']} steps={row['steps']} "
                    f"unstable={row['unstable']}",
                    flush=True,
                )
    for key, successes in totals.items():
        print(f"{key} {successes}/{args.count} ({successes / args.count:.1%})")


if __name__ == "__main__":
    main()
