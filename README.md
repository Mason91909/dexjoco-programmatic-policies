# DexJoCo Programmatic Policies

[简体中文](README.zh-CN.md) · [How the policies work](docs/policies.md) · [Reproduce](docs/reproduction.md) · [Trial records](results/README.md) · [Scoring rules](docs/review.md)

How far can a robot get with wrist cameras, proprioception and a Python program? This repository implements all **11 manipulation tasks** in the [DexJoCo MuJoCo benchmark](https://dexjoco.github.io/). Each controller uses a few wrist images to locate task landmarks, then sends a wrist pose and 16 finger targets per arm at **50 Hz**.

![Eleven simulated policies with task names, scene seeds and native outcomes](figures/tasks.gif)

*Illustrative runs from seeds 99900–99903, selected independently of the evaluation. Each panel spans one episode in normalized time. Only the viewer sees the external camera.*

## Results across 11 tasks

The programs passed **1,641 of 2,200 episodes (74.6%)** under `rand_full`. Each row uses the same 200 scene seeds and DexJoCo's native success rule. Follow a task link to inspect its Python controller.

| Task | Arms | What the program measures or corrects | Successful episodes | Rate |
|---|:---:|---|---:|---:|
| [Click mouse](zero_setup/mouse.py) | 1 | Triangulate the wheel and pad, then track a fingertip push | 176/200 | 88.0% |
| [Hammer nail](zero_setup/hammer.py) | 1 | Align the handle grasp and search around the nail head | 130/200 | 65.0% |
| [Water plant](zero_setup/water.py) | 1 | Locate the sprayer head and shift the grasp | 190/200 | 95.0% |
| [Pick bucket](zero_setup/bucket.py) | 1 | Align the food label and carry the box to the bucket | 164/200 | 82.0% |
| [Fold glasses](zero_setup/glasses.py) | 1 | Align the frame using the right lens opening | 47/200 | 23.5% |
| [Pinch tongs](zero_setup/tongs.py) | 1 | Locate the pivot and correct the approach using wrist feedback | 200/200 | 100.0% |
| [Microwave](zero_setup/microwave.py) | 2 | Register the food grasp, then coordinate transport and door motion | 174/200 | 87.0% |
| [Assembly](zero_setup/assembly.py) | 2 | Estimate surface height and align peg and socket grasps | 175/200 | 87.5% |
| [Unlock iPad](zero_setup/ipad.py) | 2 | Locate the bezel and fit a keypad grid after pickup | 142/200 | 71.0% |
| [Photograph](zero_setup/photo.py) | 2 | Triangulate the camera grip and target emblem | 146/200 | 73.0% |
| [Hanoi](zero_setup/hanoi.py) | 2 | Align the last two moves using the stationary disk | 97/200 | 48.5% |

[Scorecard CSV](results/scorecard.csv) · [All 2,200 episodes](results/episodes.csv) · [Matched replay controls](results/controls/README.md) · [Official DexJoCo reference tables](docs/dexjoco-baselines.md)

**What counts as success?** A native pass can include entering the pad with a mouse button already down or closing the tongs before lifting. The [scoring guide](docs/review.md) covers every task and checks stricter events on separate trials. The [official reference tables](docs/dexjoco-baselines.md) follow a different training and evaluation protocol and are kept separate.

## From images to actions

1. **Observe.** A task name selects a generator. It requests calibrated 640 × 640 wrist RGB at scheduled steps and receives measured robot state every 20 ms.
2. **Localize.** Color, edges, parallax and template registration yield task-specific geometry such as a handle axis, a surface height or a key position. Object poses, contact events, rewards and seeds stay in the evaluator.
3. **Act.** The program computes a trajectory directly or adapts one selected demonstration. It can adjust position, timing or hand posture using the available measurements. Once the generator finishes, the controller holds its last target.

These are hand-written programs inspired by [Code as Policies](https://code-as-policies.github.io/). Runtime requires no language model. The routines assume a known task, robot calibration, recognizable visual landmarks and specific timing. [Template selection and development](docs/data.md) used simulated trials. The scores describe transfer to new scene configurations within these tasks.

## Run it

Use Linux and Python 3.11. To verify the published scores locally, no dataset, simulator or GPU is needed.

```bash
git clone https://github.com/Mason91909/dexjoco-programmatic-policies.git
cd dexjoco-programmatic-policies
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e '.[dev]'
python -m scripts.scorecard
```

To simulate all tasks, install the pinned dependencies and configure EGL. The first preparation fetches approximately 3.34 GB of public demonstration shards.

```bash
python -m pip install -e '.[sim,data,dev]' -c constraints.txt
export MUJOCO_GL=egl
WORKERS=2 bash scripts/reproduce.sh --smoke     # one scene per task
WORKERS=2 bash scripts/reproduce.sh             # all 2,200 policy episodes
```

Read `runs/reproduction/scorecard.csv` and `episodes.csv`. Repeating a command verifies completed trials and resumes missing ones. See [reproduction](docs/reproduction.md) for local data, controls, tests and rendering the gallery.

## Controller interface

```python
from zero_setup.controller import Controller

policy = Controller("assembly")  # create once per episode, after template preparation
# At each tick, use your own synchronized observation adapter.
views = {name: read_rgb(name) for name in policy.needs()}
target = policy.command(robot_state, views)
```

| Per arm | Layout |
|---|---|
| 23 measured values | XYZ in meters, unit quaternion `wxyz`, 16 joint angles in radians |
| 22 target values | XYZ in meters, rotation vector in radians, 16 finger angles in radians |

Dual-arm state packs both poses before both hands, right first. Commands pack a complete right-arm block followed by a left-arm block. [Full interface and schedules](docs/policies.md).

**Simulation only.** Large target jumps are possible. Hardware speed, collision and force safeguards are absent.

[MIT license](LICENSE) · [Citation](CITATION.cff) · [Contributing](CONTRIBUTING.md) · [DexJoCo notice](docs/DexJoCo-LICENSE) · [Public demonstrations](https://huggingface.co/datasets/DexJoCo/DexJoCo-Datasets-LeRobot)
