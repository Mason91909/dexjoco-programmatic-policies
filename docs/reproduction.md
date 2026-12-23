# Reproduce the eleven-task suite

[Policy interface](policies.md) · [Template manifest](data.md) · [Scoring](review.md) · [Published trials](../results/README.md)

## 1. Install

The reference environment used Ubuntu 22.04 on x86-64, Python 3.11.18, MuJoCo 3.4.0 and NVIDIA EGL. Run from the repository root with a clean Python environment. No model training is required.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e '.[sim,data,dev]' -c constraints.txt
python -m pip check
bash scripts/check.sh
```

For a CPU-only review of the recorded results, install `'.[dev]'` and run `python -m scripts.scorecard`. Tests requiring Parquet or video decoding may skip without `.[data]`. The project requires neither a dataset nor a simulator to verify the published success table.

The simulation dependency builds the `dexjoco/` subdirectory of the [pinned source archive](https://github.com/brave-eai/dexjoco/tree/8d23b0fab23b17a58c4b55f3942e17013aaf8267). For a local copy install `'.[data,dev]'` and then `python -m pip install -c constraints.txt /path/to/dexjoco/dexjoco`, pointing at the upstream directory containing `pyproject.toml`.

## 2. Run the suite

The [entry point](../scripts/reproduce.sh) builds the required templates and runs all eleven tasks. The first run fetches 35 verified shards totaling about 3.34 GB. Keep the same data cache, rendering backend and template files when resuming.

```bash
export MUJOCO_GL=egl
WORKERS=2 bash scripts/reproduce.sh --smoke
WORKERS=2 bash scripts/reproduce.sh
```

| Mode | Episodes | Default output |
|---|---:|---|
| `--prepare-only` | 0 | `zero_setup/models/` or `DEXJOCO_POLICY_MODELS` |
| `--smoke` | 11, one per task | `runs/smoke-suite/` |
| Default | 2,200 | `runs/reproduction/` |
| `--controls` | 2,200 policy episodes and 1,600 control episodes | `runs/reproduction/` and its `controls/` directory |

Use `--controls` with the same output root to reuse the policy episodes. Policy runs export `episodes.csv` and `scorecard.csv`. Controls also produce `controls/pairs.csv`, `controls/builds.json` and `controls/mouse.csv`. A smoke run verifies the pipeline. A single scene per task cannot estimate the success rate.

```bash
# Local data, with downloads disabled
bash scripts/reproduce.sh --data /path/to/dexjoco_lerobot_datasets_rand_full --prepare-only

# Reuse prepared templates and run the full protocol including matched controls
WORKERS=2 bash scripts/reproduce.sh --skip-prepare --controls

# A single task and one independent output directory
python -m zero_setup.evaluate --tasks assembly --start 99000 --count 1 --output runs/one
python -m zero_setup.summary --runs runs/one
```

Set `WORKERS=1` if memory is limited. A positional path changes the output directory, for example `bash scripts/reproduce.sh runs/check-b --smoke --skip-prepare`. Keep smoke and full runs in separate directories. Never run two coordinators against one output path.

## 3. Check the protocol

| Purpose | Seeds, inclusive | Record selection |
|---|---|---|
| Policy evaluation | 99000–99099 and 99300–99399 | One episode per task and seed |
| Raw demonstration replay | Same seeds | Only tasks with a matching unmodified template |
| Finger timing checks | 99500–99599 | Both push and lift-and-tap variants |
| Behavior audits | 99700–99739 or 99800–99829 | [Separate event definitions and commands](../results/controls/README.md) |
| Gallery | 99900–99903 | First native pass per task, otherwise the first failure |

- The [evaluation adapter](../zero_setup/sim.py) requests `policy_mode=True`, `randomize=True`, `randomize_dynamics=False` and `render_mode="rgb_array"`. The visual and placement randomization corresponds to `rand_full`. There is no object-only score for these programs.
- Each trial starts a fresh simulator process. The adapter skips real-time sleep and unused frames while keeping the 20 ms control period and native physics updates. A pass requires the terminating `info["succeed"]`, no MuJoCo warning and simulated time drift of at most 10 µs.
- Every run saves a JSON per episode under `policy/<task>/<seed>.json`. Repeating the command verifies checksums and skips matching records. Changed files, builds or templates require a separate output directory. Missing or duplicate episodes fail validation.
- The [published evaluation](../results/README.md) consolidates compatible source-checkout records. An installed build or a different graphics stack can produce slightly different images, commands and outcomes. Use the supplied logs to reproduce published counts exactly. Use fresh seeds for new development.

## 4. Render the gallery

After preparing templates, install FFmpeg on the system path and run `python -m scripts.preview_tasks`. It writes `figures/tasks.gif`. The recorder samples an external camera outside the policy, normalizes each clip's duration and prints the attempted seeds and outcomes. The recording is for illustration only.

If EGL fails, check GPU driver access and the host packages `libegl1`, `libgl1` and `libglib2.0-0`. On a read-only installation set `DEXJOCO_POLICY_MODELS` to a writable path before both preparation and evaluation.
