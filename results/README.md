# Trial records for all 11 tasks

[Scorecard](scorecard.csv) · [2,200 policy episodes](episodes.csv) · [Replay and event checks](controls/README.md) · [Reproduction](../docs/reproduction.md)

One row in `episodes.csv` represents one complete simulation, identified by task and scene seed. The table includes failures. Every task uses 99000–99099 and 99300–99399, yielding two sets of 100 scenes under `rand_full`. The headline score is **1,641/2,200 (74.6%)**. Each task has equal weight.

| Controller | 99000–99099 | 99300–99399 | Native passes | Rate | Raw replay |
|---|---:|---:|---:|---:|---:|
| [`mouse`](../zero_setup/mouse.py) | 85/100 | 91/100 | 176/200 | 88.0% | — |
| [`hammer`](../zero_setup/hammer.py) | 67/100 | 63/100 | 130/200 | 65.0% | — |
| [`water`](../zero_setup/water.py) | 95/100 | 95/100 | 190/200 | 95.0% | 32.5% |
| [`bucket`](../zero_setup/bucket.py) | 83/100 | 81/100 | 164/200 | 82.0% | 80.0% |
| [`glasses`](../zero_setup/glasses.py) | 28/100 | 19/100 | 47/200 | 23.5% | 20.5% |
| [`tongs`](../zero_setup/tongs.py) | 100/100 | 100/100 | 200/200 | 100.0% | 4.5% |
| [`microwave`](../zero_setup/microwave.py) | 90/100 | 84/100 | 174/200 | 87.0% | — |
| [`assembly`](../zero_setup/assembly.py) | 85/100 | 90/100 | 175/200 | 87.5% | — |
| [`ipad`](../zero_setup/ipad.py) | 72/100 | 70/100 | 142/200 | 71.0% | 4.0% |
| [`photo`](../zero_setup/photo.py) | 72/100 | 74/100 | 146/200 | 73.0% | 5.0% |
| [`hanoi`](../zero_setup/hanoi.py) | 50/100 | 47/100 | 97/200 | 48.5% | 10.5% |

A dash indicates that no matched raw replay was recorded. The [native success rules](../docs/review.md) differ by task. The mouse entry uses the push policy and Hanoi begins with two moves remaining. The [official DexJoCo tables](../docs/dexjoco-baselines.md) describe a separate protocol.

## Verify the release locally

```bash
python -m scripts.scorecard       # verify all counts and matched controls
python -m scripts.report_suite    # include behavior checks
python -m zero_setup.paired       # inspect changes on matched seeds
```

The main table consolidates previously recorded source-checkout runs made under the same simulator revision, seed schedule, input limits and native criteria. Each task contributes only one policy outcome per seed. The verifier checks the primary table against the archived [source records](source-main.csv) and the policy columns in [paired records](controls/pairs.csv). The latter include 1,400 separate raw demonstration replays. Do not append either input table to the combined CSV.

The installation check, repeated movements, behavior audits, development scenes and gallery are excluded from the main table. The programs use known tasks and hand-selected demonstrations. Their results do not estimate performance on unseen tasks.

## Record fields

- `success` and `unstable` are binary. A numerical warning or timing failure overrides native success. `steps` is the number of completed commands.
- `held_from` is the zero-based first control step holding the last command after the plan ended. Empty means this did not happen before termination. `max_xyz_step_m` is the largest Euclidean change between consecutive target positions, taking the larger arm on each step. It excludes the jump from measured reset pose to the first command.
- Event times are **one-based** completed steps. A blank means absent or inapplicable. `mouse_on_pad_first`, `pressed_first` and `pressed_on_pad_first` refer to first occurrences of on-pad, down and their intersection. `held_before_entry_press` tests whether the preceding sample was already down. `pressed_at_end` is the final button state.
- `stable_pad_rising_edge` and `ordered_click` are the [new press and ordered release events](../docs/review.md). `ordered_release_first` is the first qualifying release. `peg_bottom_contact_first` is the first positive assembly contact counter.
- `first_rgb_sha256` hashes the first requested image (left wrist for dual tasks). `initial_state_sha256` hashes only robot proprioception, usually constant across seeds. `actions_sha256` covers all policy targets as little-endian float64.
- `version` identifies a configuration in the [runtime manifest](builds.json) or [control manifest](controls/builds.json). It covers the evaluation and policy files, calibration, any template, selected library versions and GL backend. It omits GPU driver details and some transitive dependencies. It cannot uniquely identify the runtime. In particular mouse versions match across the two installations.

## Runtime sensitivity

The [installed wheel](main.csv) and [source checkout](source-main.csv) cover 800 corresponding scenes. The [installed](mouse.csv) and [source](source-mouse.csv) movement diagnostics cover 200 corresponding trials per environment. These repeats check sensitivity to the software stack. They do not increase the primary sample size.

Both installations use the same DexJoCo commit. The wheel environment used PyOpenGL 4.0.0, GLFW 2.11.1 and PyAV 17.1.0. The source environment used 3.1.10, 2.11.0 and 17.0.1, respectively. The rebuilt templates differ slightly in floating point. Across the 800 main trials the initial robot hashes agree, two entire command hashes agree and 27 native outcomes differ. In a separate seed-99000 mouse check, 244 of 9,830,400 RGB channel values across eight views differed by one intensity unit. This example does not identify a cause of changed outcomes.

## Rebuild from the original JSON logs

Download the archive and `SHA256SUMS` from [v0.1.0](https://github.com/Mason91909/dexjoco-programmatic-policies/releases/tag/v0.1.0) into `runs/archive/v1/` and from [v0.2.0](https://github.com/Mason91909/dexjoco-programmatic-policies/releases/tag/v0.2.0) into `runs/archive/v2/`. Keep the two checksum files separate. Run the following from the repository root.

```bash
(cd runs/archive/v1 && sha256sum -c SHA256SUMS && tar -xzf episode-records.tar.gz)
(cd runs/archive/v2 && sha256sum -c SHA256SUMS && tar -xzf additional-records.tar.gz)
python -m zero_setup.paired --runs runs/archive/v2/additional --output runs/archive/check
cmp results/controls/pairs.csv runs/archive/check/pairs.csv
python - <<'PY'
from pathlib import Path
from scripts.run_suite import export_episodes
from zero_setup.summary import read_runs, validate

base = Path("runs/archive")
rows = read_runs([base / "v1/records/source/main", base / "v2/additional/policy"])
validate(rows)
rows.sort(key=lambda r: (r["task"], r["seed"]))
export_episodes(base / "episodes.csv", rows)
PY
cmp results/episodes.csv runs/archive/episodes.csv
```

The recordings contain checksums, command digests and per-view hashes. Raw demonstrations, RGB frames and action arrays are excluded. For fresh simulations choose a clean directory. Source edits can change a run signature even if task behavior is unchanged.
