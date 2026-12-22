# Reading the trial records

This directory contains local simulations only. See the [published DexJoCo reference tables](../docs/dexjoco-baselines.md) separately. The experimental protocols are not matched for ranking.

For the **seven added tasks**, see [paired results and audits](additional/README.md). The rest of this page documents the original four.

One row represents one simulated episode. Failures are included. A scene seed can appear in multiple tasks or variants. Use `(task, mouse_mode, seed)` as a key **within a file**. Run `python -m zero_setup.summary` for the installed environment or add `--source` for the repeat. [Development trials](development.csv) are excluded from both summaries.

| Evaluation | Installed wheel | Source checkout | Episodes per file |
|---|---|---|---:|
| Four tasks | [main.csv](main.csv) | [source-main.csv](source-main.csv) | 800 |
| Matched mouse variants | [mouse.csv](mouse.csv) | [source-mouse.csv](source-mouse.csv) | 200 |

## Installed run

| Task | 99000–99099 | 99300–99399 | Combined | Approx. 95% Wilson interval | Different native outcome in repeat |
|---|---:|---:|---:|---:|---:|
| Hammer | 65/100 | 63/100 | 64.0% | 57.1–70.3% | 6/200 |
| Mouse push | 87/100 | 86/100 | 86.5% | 81.1–90.6% | 17/200 |
| Microwave | 91/100 | 85/100 | 88.0% | 82.8–91.8% | 2/200 |
| Assembly | 86/100 | 91/100 | 88.5% | 83.3–92.2% | 2/200 |

Intervals describe variation across the sampled scenes under a fixed program and runtime. They ignore development selection, repeated experiments on these seeds and changes of renderer. No test-set optimization claim or comparison with the official learned models follows from this table.

## Fields

- `success` and `unstable` are binary. A numerical warning or timing failure overrides native success. `steps` is the number of completed commands.
- `held_from` is the zero-based first control step holding the last command after the plan ended. Empty means this did not happen before termination. `max_xyz_step_m` is the largest Euclidean change between consecutive target positions, taking the larger arm on each step. It excludes the jump from measured reset pose to the first command.
- Event times are **one-based** completed steps. A blank means absent or inapplicable. `mouse_on_pad_first`, `pressed_first` and `pressed_on_pad_first` refer to first occurrences of on-pad, down and their intersection. `held_before_entry_press` tests whether the preceding sample was already down. `pressed_at_end` is the final button state.
- `stable_pad_rising_edge` and `ordered_click` are the [new press and ordered release events](../docs/review.md). `ordered_release_first` is the first qualifying release. `peg_bottom_contact_first` is the first positive assembly contact counter.
- `first_rgb_sha256` hashes the first requested image (left wrist for dual tasks). `initial_state_sha256` hashes only robot proprioception, usually constant across seeds. `actions_sha256` covers all policy targets as little-endian float64.
- `version` identifies an entry in [builds.json](builds.json). It covers the evaluation and policy files, calibration, any template, selected library versions and GL backend. It omits GPU driver details and some transitive dependencies. It cannot uniquely identify the runtime. In particular mouse versions match across the two installations.

## Reproducibility boundaries

Both installations use the same DexJoCo commit. The wheel environment used PyOpenGL 4.0.0, GLFW 2.11.1 and PyAV 17.1.0. The source environment used 3.1.10, 2.11.0 and 17.0.1, respectively. The rebuilt templates differ slightly in floating point. Across the 800 main trials the initial robot hashes agree, two entire command hashes agree and 27 native outcomes differ. In a separate seed-99000 mouse check, 244 of 9,830,400 RGB channel values across eight views differed by one intensity unit. This example does not identify a cause of changed outcomes.

[Raw JSON records](https://github.com/919095356/dexjoco-programmatic-policies/releases/tag/v0.1.0) include per-view hashes, versions, event timing and checksums. To verify the main CSV from the extracted archive, run the following from the repository root.

```bash
tar -xzf episode-records.tar.gz
python -m zero_setup.summary --protocol main --runs records/installed/main --csv runs/verified.csv
cmp results/main.csv runs/verified.csv
python -m zero_setup.summary --protocol mouse --runs records/installed/push records/installed/click --csv runs/verified-mouse.csv
cmp results/mouse.csv runs/verified-mouse.csv
```

Replace `installed` with `source` and compare against `source-*.csv` to check the other run. No demonstrations, raw images or action arrays are included in the archive.
