# Demonstrations and calibration

Each program uses the same [fixed camera calibration](../zero_setup/calibration.json). The geometry-only routine plans from wrist images and measured state. Each demonstration-based program uses one selected episode from the [DexJoCo LeRobot rand_full dataset](https://huggingface.co/datasets/DexJoCo/DexJoCo-Datasets-LeRobot/tree/5a57c54e55dc5858dd9fb949c5f67c0c9716e6b3/dexjoco_lerobot_datasets_rand_full). The template builders run on CPU.

## Source manifest

| Task and builder | Dataset directory | Episode | Frames | Shard download |
|---|---|---:|---:|---:|
| [Mouse](../zero_setup/mouse.py) | `click_mouse` | — | — | None |
| [Hammer](../zero_setup/fit_hammer.py) | `hammer_nail` | 5 | 266 | 215.5 MB |
| [Water](../zero_setup/fit_water.py) | `water_plant` | 3 | 335 | 217.9 MB |
| [Bucket](../zero_setup/fit_bucket.py) | `pick_bucket` | 22 | 364 | 223.1 MB |
| [Glasses](../zero_setup/fit_glasses.py) | `fold_glasses` | 12 | 340 | 221.5 MB |
| [Tongs](../zero_setup/fit_tongs.py) | `pinch_tongs` | 0 | 401 | 220.8 MB |
| [Microwave](../zero_setup/fit_microwave.py) | `bimanual_microwave_cook` | 32 | 509 | 454.2 MB |
| [Assembly](../zero_setup/fit_assembly.py) | `bimanual_assembly` | 62 | 455 | 444.8 MB |
| [iPad](../zero_setup/fit_ipad.py) | `bimanual_unlock_ipad` | 1 | 304 | 435.3 MB |
| [Photo](../zero_setup/fit_photo.py) | `bimanual_photograph` | 25 | 275 | 436.3 MB |
| [Hanoi](../zero_setup/fit_hanoi.py) | `bimanual_hanoi` | 14 | 942 | 465.8 MB |

The [download manifest](../zero_setup/prepare.py) pins dataset revision `5a57c54e55dc5858dd9fb949c5f67c0c9716e6b3`. The 35 required files total 3,335,019,725 bytes. Each task uses episode metadata, a data shard and one video shard per wrist. Files contain multiple episodes. SHA-256 verification precedes decoding.

## Build locally

```bash
python -m pip install -e '.[data]' -c constraints.txt
python -m zero_setup.prepare                          # all ten templates
python -m zero_setup.prepare --tasks water assembly   # or a subset
```

The default downloader uses the Hugging Face cache. Use `--cache-dir /path/to/cache` for a specific directory and `HF_HUB_OFFLINE=1` for a populated offline cache.

## Use an existing local dataset

Passing `--data` disables downloads. Supply the extracted `rand_full` directory or its parent. Keep the official filenames and directory structure. A subset containing the original shards for the requested tasks is sufficient.

```bash
python -m zero_setup.prepare --tasks hammer \
  --data /path/to/dexjoco_lerobot_datasets_rand_full
```

For example, the hammer task reads only these files under the supplied directory.

```text
hammer_nail/
├── meta/episodes/chunk-000/file-000.parquet
├── data/chunk-000/file-000.parquet
└── videos/observation.images.wrist/chunk-000/file-000.mp4
```

A checksum error indicates different file contents. Check for an incomplete download, Git LFS pointers, a different dataset revision or re-encoded files. Running without `--data` retrieves the pinned shards.

## Template location and verification

By default, the builder creates one `zero_setup/models/<task>.npz` per requested demonstration. Both preparation and evaluation honor `DEXJOCO_POLICY_MODELS`. An explicit `--output` takes precedence during preparation only. For read-only installations, use a writable directory and keep the variable set for evaluation.

```bash
export DEXJOCO_POLICY_MODELS="$HOME/.cache/dexjoco-policy-models"
python -m zero_setup.prepare
```

Templates are replaced atomically. Keep the same templates during a resumed evaluation. Differences in floating-point libraries may alter geometry estimates and archive digests.

## What is extracted

The reader orders a selected episode by frame index, loads `observation.state` and `action` and resolves wrist video timestamps from metadata. Per-arm dimensions are 23 measured values and 22 absolute targets. Each builder declares its offline `REQUIRED_FRAMES`. The [policy guide](policies.md) lists the separate online image schedule.

Builders store geometric references, timing and selected commands. Some store images or masks extracted from RGB. For instance, hammer retains the first 178 commands, microwave stores two reference views and a color-derived mask, and assembly keeps contours for both grasps. Programs with replay controls retain a copy of the original action sequence before fitting. No object poses, contact labels, rewards or hand-annotated target pixels are used. Keep demonstration-derived archives out of source control and consult the [dataset card](https://huggingface.co/datasets/DexJoCo/DexJoCo-Datasets-LeRobot) before redistributing them.

## Development and selection

Using one stored trajectory per program does not describe the development budget. The builders reconstruct selected templates without repeating the search. The following decisions used development scenes and the simulator's episode outcomes.

- Hammer template 5 followed a screen of eight candidate demonstrations on five development scenes. Three were compared further on 20 scenes.
- Microwave template 32 was the shortest of the four demonstrations passing three development scenes among the 55 shortest candidates screened.
- Assembly template 62 followed a screen of ten candidates on six development scenes, with further evaluation of two finalists.
- The [initial development sweep](../results/controls/development.csv) has 160 **raw replay** trials. For each of bucket, glasses, tongs, photo and Hanoi we screened eight short candidates with wrist footage in the first shards, on seeds 97100–97103. This file describes that sweep only. Additional design choices used development scenes in 97100–97119 and, for some programs, 97200–97219.
- Bucket episode 22 passed 4/4. No glasses or photo candidate passed on the four seeds, so short trajectories were used. Hanoi episode 14 gave the only passing replay in that sweep. Tracking feedback changed the development score on bucket from 14 to 16 of 20, on Hanoi from 6 to 8, and on glasses from 7 to 5. We omitted it for glasses.
- Tongs episode 0 had 0/4 in the initial sweep. With wrist feedback it passed 20/20 versus 17/20 for episode 19 on 97100–97119. We selected episode 0. Water used a median-length example and iPad a short example. Water's landmark detector and the iPad correction were also developed using simulated outcomes.

The search included seeds 97100–97119 and, for some tasks, 97200–97219. The tapping schedule used 97500–97519. See the [development log](../results/development.csv) and [scoring checks](review.md). The main seeds come from disjoint ranges. Some main scenes have been evaluated more than once. Future policy development should reserve new scenes.
