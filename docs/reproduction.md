# Reproduce the evaluations

The reference platform was Ubuntu 22.04 on x86-64, Python 3.11.18, MuJoCo 3.4.0 and NVIDIA EGL (RTX 5080, driver 595.99.02). There is no neural network to train. CPU-only machines can inspect the published data and run the unit tests. The simulator requires a working renderer.

Sections 2–4 describe the original four tasks. The [additional seven](../results/additional/README.md) use the same installation. They have their own preparation command, replay controls and audit scripts.

## 1. Install

Run from the repository root. Use a clean Python 3.11 environment, with no unrelated packages on `PYTHONPATH`. On minimal Ubuntu installations the EGL driver, `libegl1`, `libgl1` and `libglib2.0-0` may be needed.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e '.[sim,data,dev]' -c constraints.txt
python -m pip check
bash scripts/check.sh
```

The `sim` extra downloads the [DexJoCo source archive](https://github.com/brave-eai/dexjoco/tree/8d23b0fab23b17a58c4b55f3942e17013aaf8267) and builds its `dexjoco/` subdirectory. The reference wheel was built locally at this commit. To reuse a local checkout instead of downloading the archive, install `'.[data,dev]'` and run `python -m pip install -c constraints.txt /path/to/dexjoco/dexjoco`, where the final directory contains the upstream `pyproject.toml`. Do not pass the checkout root.

**Without a simulator**, use `python -m pip install -e '.[dev]'` and `bash scripts/check.sh`. Tests requiring Parquet and video codecs skip until `[data]` is installed. To just read the scores run `python -m zero_setup.summary` from this repository root. This command reads committed CSV files, without running any episode.

## 2. Run one scene

```bash
export MUJOCO_GL=egl
python -m zero_setup.evaluate --tasks mouse --start 99500 --count 1 --output runs/smoke
python -m zero_setup.summary --runs runs/smoke
```

Inspect `runs/smoke/mouse/99500.json`. It contains the outcome, number of steps, stability flags, diagnostics, command digest, initial robot state digest, view timestamps and RGB hashes. It has no raw video. The two mouse modes need separate output directories.

If EGL initialization fails, check the host renderer and driver access. A different OpenGL backend may change pixels and outcomes. Keep each backend in a separate output directory and report the backend when comparing results.

## 3. Prepare templates and run the study

The [data guide](data.md) explains the public files, hashes and local-data option. Preparation writes three templates. For a noneditable installation, set `DEXJOCO_POLICY_MODELS` to a writable path **before** preparing and keep it set during evaluation.

```bash
python -m zero_setup.prepare --tasks hammer microwave assembly
python -m zero_setup.evaluate --tasks hammer mouse microwave assembly \
    --start 99000 --count 1 --output runs/four
WORKERS=2 bash scripts/reproduce.sh runs/reproduction
```

[The script](../scripts/reproduce.sh) runs the following protocol. To resume an interrupted run, execute the same command. A modified payload, controller version or template digest triggers an error. Choose a new output directory for changed code or dependencies. Do not run two coordinators against the same output path.

| Experiment | Seeds inclusive | Trials | Record path under `runs/reproduction/` |
|---|---|---:|---|
| Main, four tasks, mouse push | 99000–99099, 99300–99399 | 800 | `main/<task>/<seed>.json` |
| Mouse push | 99500–99599 | 100 | `push/mouse/<seed>.json` |
| Mouse lift and tap | 99500–99599 | 100 | `click/mouse/<seed>.json` |

By default two worker processes run concurrently. Use `WORKERS=1` if resources are limited. Each trial gets a fresh process. The simulator receives `policy_mode=True`, `randomize=True`, `randomize_dynamics=False`, `render_mode="rgb_array"` and the listed seed. This is the visual and placement randomization configuration referred to here as `rand_full`. There is no object-only arm of this study. Step limits are hammer 1,000, mouse 1,200, microwave 1,100 and assembly 1,500.

The adapter skips real-time sleeping and rendering on steps without a camera request. It keeps the native physics substeps and success rule. Success requires the environment's `info["succeed"]` with no MuJoCo warning or simulated-clock error above 10 µs. An unfinished trial or invalid observation raises an error. The summary checks all expected seeds, including failures. A process crash cannot silently reduce the denominator.

## 4. Compare

```bash
python -m zero_setup.summary --runs runs/reproduction/main --protocol main
python -m zero_setup.summary --runs runs/reproduction/push runs/reproduction/click --protocol mouse
```

The script writes `main.csv` and `mouse.csv` under the run directory. Compare to the [published records](../results/README.md) by task, mode and seed. Do not expect bitwise reproducibility across graphics stacks. Matching initial robot-state hashes alone cannot establish that object geometry and pixels are identical.

### Development data and selection

The programs evolved on this benchmark. The first main batch reuses scenes from an earlier comparison. The second batch was added for replication. The packaged reruns revisit both batches. A future study should reserve unseen seeds and new objects.

- Hammer template 5 followed a screen of eight candidate demonstrations on five development scenes. Three were compared further on 20 scenes.
- Microwave template 32 was the shortest of the four demonstrations passing three development scenes among the 55 shortest candidates screened.
- Assembly template 62 followed a screen of ten candidates on six development scenes, with further evaluation of two finalists.
- Those searches used seeds in 97100–97119. The templates were fixed before the main evaluation. The preparation script reconstructs the selected artifacts and does not repeat selection. The separate [mouse ablation](review.md) used development seeds 97500–97519.

A single stored example per task understates development effort. This setup does not establish one-shot learning or a fair comparison against models trained under a different data budget.
