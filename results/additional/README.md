# Seven new tasks, each paired with demonstration replay

[中文报告](../../docs/eleven-tasks.zh-CN.md) · [Controller design and selection](../../docs/added-programs.md) · [Scoring rules](../../docs/new-task-criteria.md) · [1,400 pairs](pairs.csv) · [Builds](builds.json) · [Original four tasks](../README.md)

These are exploratory runs of task-specific programs. The [DexJoCo authors’ published results](../../docs/dexjoco-baselines.md) have a separate protocol. Differences in development, observations, timing and evaluation scenes preclude a head-to-head ranking.

The original four tasks averaged **81.9%** in the source environment. The seven added tasks averaged **70.4%** versus **22.4%** for replay. All eleven together reached **74.6%** (1,641/2,200). This is a descriptive mean of native success rates across eleven individually written programs. We use [the original source run](../source-main.csv) with mouse push exactly once. The wheel repeat, mouse tapping experiment, development, audits and preview are excluded.

## Does the complete program improve on replay?

For each task, both arms of the comparison use the same demonstration and the same 200 scene seeds. Replay sends the original absolute commands, then holds the last one. The program may also change timing, add an active scan or use measured wrist feedback. We did not run a replay control for the original four.

| Task | Replay A / B | Program A / B | Replay | Program | Change, percentage points | Gains / losses |
|---|---:|---:|---:|---:|---:|---:|
| Tongs | 4 / 5 | 100 / 100 | 4.5% | 100.0% | +95.5 | 191 / 0 |
| Water | 32 / 33 | 95 / 95 | 32.5% | 95.0% | +62.5 | 126 / 1 |
| Bucket | 84 / 76 | 83 / 81 | 80.0% | 82.0% | +2.0 | 19 / 15 |
| Photo | 6 / 4 | 72 / 74 | 5.0% | 73.0% | +68.0 | 142 / 6 |
| iPad | 6 / 2 | 72 / 70 | 4.0% | 71.0% | +67.0 | 134 / 0 |
| Hanoi | 15 / 6 | 50 / 47 | 10.5% | 48.5% | +38.0 | 86 / 10 |
| Glasses | 25 / 16 | 28 / 19 | 20.5% | 23.5% | +3.0 | 26 / 20 |

A and B are success counts out of 100 on seeds 99000–99099 and 99300–99399. A gain is a failure under replay and a success under the program, a loss is the reverse. Unadjusted two-sided exact binomial tests on discordant pairs give p = 0.608 for bucket, p = 0.461 for glasses and p < 0.001 for each of the other five. These exploratory comparisons concern the chosen templates under this simulator. The two small gains are inconclusive. In particular, high bucket success alone is weak evidence for useful adaptation.

**Matching.** All 1,400 pairs matched on seed and initial robot state. Only 181 pairs had an identical first RGB hash (left wrist for dual-arm tasks). Separate renders can differ, and robot hashes alone cannot verify the entire scene. Replay ignores images. All 2,800 trial records are included, with zero numerical or timing failures. A missing visual feature can end a generator early. A nonempty hold field also occurs on ordinary template exhaustion.

**Runtime.** [DexJoCo 8d23b0f](https://github.com/brave-eai/dexjoco/tree/8d23b0fab23b17a58c4b55f3942e17013aaf8267) source checkout, Python 3.11.18, MuJoCo 3.4.0, EGL, 20 ms control, `randomize=True`, `randomize_dynamics=False`. The [evaluation revision](https://github.com/919095356/dexjoco-programmatic-policies/tree/3cd23cdbc7f933e4234784e0632e23b4a3a0ef96) records the exact source files. Release cleanup changed an import order and the package docstring, which changes the run signature. Use a new directory to rerun simulations. [Installation and environment differences](../../docs/reproduction.md) explain why a rerun need not be bitwise identical.

## Why 100% on tongs deserves a second look

The native counter remembers closures before lifting. It can also end the episode before the final reopening. We separately required native success **and** three complete open → close → reopen cycles in the last uninterrupted interval at least 10 cm above the table, observed by native termination. Open is ≥ 0.10 rad, closed is ≤ −0.07 rad. A reopening can start the next cycle.

| Cohort, independent of the main test | Native | Three complete cycles while lifted |
|---|---:|---:|
| [Initial check](tongs-audit.csv), 99700–99729 | 30/30 | 0/30 |
| [Matched follow-up](tongs-timing.csv), original, 99800–99829 | 30/30 | 0/30 |
| Same follow-up, retimed fingers | 29/30 | **28/30** |

In the initial audit, every rollout showed one complete cycle while lifted. The first arming event occurred below the threshold. We cannot infer what would happen after termination. The [intervention](../../scripts/tongs_timing.py) preserves wrist targets in the template, softens the grasp from tick 95 and schedules three 40-tick cycles from tick 210. It uses finger poses from demonstration ticks 95, 210 and 240. Six blends were explored on 97100 and the selected one checked on 97101–97109. In the follow-up, all initial robot states and the first 95 commands matched within pairs. Wrist image sequence hashes differed in every pair. These results are separate from the 200 primary trials.

## Where glasses fail

In a [separate 40-episode audit](glasses-audit.csv) on 99700–99739, the reconstructed native counter and termination agreed throughout 37,140 control steps. Both hinges exceeded 1.1 rad together in 23 scenes. The reference point entered the case bounds in 20. Only 13 met both requirements at the same instant and 12 held them for the required 50 consecutive ticks.

| Mutually exclusive outcome | Trials |
|---|---:|
| Neither event | 11 |
| Fold only | 9 |
| Inside only | 6 |
| Both at different times only | 1 |
| Simultaneous for fewer than 50 ticks | 1 |
| Native success | 12 |

This points to achieving the joint condition as the larger problem in this sample. The criterion uses an axis-aligned box around a reference point and does not require release. A useful next test would recheck hinge state and locate the case after pickup.

## Reproduce

After the [installation](../../docs/reproduction.md#1-install), run from the repository root.

```bash
export MUJOCO_GL=egl
python -m zero_setup.prepare --tasks water ipad bucket glasses tongs photo hanoi
WORKERS=2 bash scripts/reproduce_additional.sh runs/additional
# Optional, separate diagnostic cohorts and selected visualization
python -m scripts.audit_glasses
python -m scripts.audit_tongs
python -m scripts.tongs_timing
python -m scripts.preview_tasks   # also needs ffmpeg
```

The [script](../../scripts/reproduce_additional.sh) resumes verified episodes and exports `runs/additional/summary/{pairs.csv,builds.json}`. The diagnostics write CSVs under `runs/`. For a short smoke test pass `--tasks water --start 99960 --count 1 --output runs/water` to `python -m zero_setup.evaluate`, then repeat with `--replay` and a separate directory. The paired exporter expects the **complete** study.

For a CPU-only check of committed data, run `python -m zero_setup.paired` and `python -m scripts.report_suite`. To independently rebuild the CSV from the [v0.2.0 raw records](https://github.com/919095356/dexjoco-programmatic-policies/releases/tag/v0.2.0), download both release assets into the repository root and run

```bash
sha256sum -c SHA256SUMS
mkdir -p runs/verify
tar -xzf additional-records.tar.gz -C runs/verify
python -m zero_setup.paired --runs runs/verify/additional --output runs/verify/export
cmp results/additional/pairs.csv runs/verify/export/pairs.csv
cmp results/additional/builds.json runs/verify/export/builds.json
```

Each [pair](pairs.csv) contains a task, seed, initial robot digest, first-view match flag, and outcome, stability, steps, first hold tick, largest consecutive XYZ target jump in meters, action digest and build ID for each arm of the comparison. No raw demonstrations or image arrays are in the archive. [Development trials](development.csv) are kept separate.
