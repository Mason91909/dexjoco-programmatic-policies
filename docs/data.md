# Rebuilding the demonstration templates

Mouse works without any dataset. Each of the ten remaining programs uses one fixed demonstration from the [DexJoCo LeRobot `rand_full` release](https://huggingface.co/datasets/DexJoCo/DexJoCo-Datasets-LeRobot/tree/5a57c54e55dc5858dd9fb949c5f67c0c9716e6b3/dexjoco_lerobot_datasets_rand_full). The repository ships the extraction code and robot hand-eye calibration. Each template is built locally on CPU. Preparation needs neither a simulator nor a graphics device.

Development trials influenced template selection and controller tuning. See [how the seven added programs were designed](added-programs.md). See the [candidate counts and selection protocol](reproduction.md#development-data-and-selection) before interpreting this as a low-data result.

## Download only the required shards

From the repository root in a Python 3.11 environment, run

```bash
python -m pip install -e '.[data]'
python -m zero_setup.prepare --tasks hammer microwave assembly
```

For one task, use e.g. `python -m zero_setup.prepare --tasks microwave`. Omitting `--tasks` prepares the three original templates below. The default download uses the Hugging Face cache. To choose a different cache, pass `--cache-dir /path/to/cache`. To reuse a complete cache offline, set `HF_HUB_OFFLINE=1` and use the same cache directory.

| Task | Dataset directory | Episode index | Frames in episode | Wrist RGB indices used | Files | Download |
|---|---|---:|---:|---|---:|---:|
| Hammer | `hammer_nail` | 5 | 266 | 0, 17, 24, 28, 32, 36 | 3 | 215.5 MB |
| Microwave | `bimanual_microwave_cook` | 32 | 509 | Left 0–31, right 0–79 | 4 | 454.2 MB |
| Assembly | `bimanual_assembly` | 62 | 455 | Both 0, 10, 20, 30, 40, 50 | 4 | 444.8 MB |

The 11 files total 1,114,434,288 bytes. Video and Parquet shards contain multiple episodes. The builders select only the indices above, all zero-based. Each task downloads one episode metadata file, one data file and one MP4 file per wrist. No external camera video is required. [The manifest](../zero_setup/prepare.py) pins revision `5a57c54e55dc5858dd9fb949c5f67c0c9716e6b3` and checks each file against its SHA-256 digest before decoding.

## Seven additional templates

```bash
python -m zero_setup.prepare --tasks water ipad bucket glasses tongs photo hanoi
```

These add 24 files totaling 2,220,585,437 bytes. Each task uses shard 000 for episode metadata, state and actions, and each wrist video. [Program details](added-programs.md) give the online views. The offline frame lists are in each builder's `REQUIRED_FRAMES`. The template includes the original commands for the replay control.

| Program and builder | Dataset directory | Episode | Frames | Download |
|---|---|---:|---:|---:|
| [Water](../zero_setup/fit_water.py) | `water_plant` | 3 | 335 | 217.9 MB |
| [iPad](../zero_setup/fit_ipad.py) | `bimanual_unlock_ipad` | 1 | 304 | 435.3 MB |
| [Bucket](../zero_setup/fit_bucket.py) | `pick_bucket` | 22 | 364 | 223.1 MB |
| [Glasses](../zero_setup/fit_glasses.py) | `fold_glasses` | 12 | 340 | 221.5 MB |
| [Tongs](../zero_setup/fit_tongs.py) | `pinch_tongs` | 0 | 401 | 220.8 MB |
| [Photo](../zero_setup/fit_photo.py) | `bimanual_photograph` | 25 | 275 | 436.3 MB |
| [Hanoi](../zero_setup/fit_hanoi.py) | `bimanual_hanoi` | 14 | 942 | 465.8 MB |

## Use an existing local dataset

Passing `--data` disables downloads. Supply the extracted `rand_full` directory or its parent. Keep the official filenames and directory structure. A subset containing the original shards for the requested tasks is sufficient.

```bash
python -m zero_setup.prepare --tasks hammer microwave assembly \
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
python -m zero_setup.prepare --tasks hammer microwave assembly
python - <<'PY'
from zero_setup.controller import read_model

for task, episode in (("hammer", 5), ("microwave", 32), ("assembly", 62)):
    model = read_model(task)
    assert int(model["episode"]) == episode
    print(task, sorted(model))
PY
```

The builder replaces each template only after the new archive has been written. Keep the same files while resuming an evaluation. Floating-point libraries can produce small differences in triangulation, and archive hashes may differ across installations.

## What the templates contain

The reader filters Parquet rows by `episode_index`, orders them by `frame_index` and extracts `observation.state` and `action`. The two vectors have 23 and 22 values per arm, respectively. It maps the requested wrist frames to the correct MP4 timestamps using the episode metadata. The builders use these signals and [fixed wrist calibration](../zero_setup/calibration.json). They require no object poses, contact labels, task rewards or manual annotation of target pixels.

- [Hammer](../zero_setup/fit_hammer.py) estimates nail and handle references from multiple wrist views, extracts timing from wrist height and keeps the first 178 commands.
- [Microwave](../zero_setup/fit_microwave.py) estimates a red target center from right-wrist parallax and a vertical displacement scale from the left-wrist image sequence. The template stores the command trajectory, two reference images, a segmentation mask and corresponding reference values.
- [Assembly](../zero_setup/fit_assembly.py) uses both wrists to recover a reference work surface. It retains the command trajectory, grasp indices, peg and socket contours and alignment references.

The generated archives contain demonstration-derived data, including RGB pixels and robot commands. Keep them out of source control and consult the [upstream dataset card](https://huggingface.co/datasets/DexJoCo/DexJoCo-Datasets-LeRobot) before sharing them.
