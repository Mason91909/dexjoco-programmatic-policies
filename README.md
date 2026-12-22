# DexJoCo Programmatic Policies

[中文说明](README.zh-CN.md) · [Policy walkthrough](docs/policies.md) · [Reproduction](docs/reproduction.md) · [Evaluation audit](docs/review.md) · [Trial data](results/README.md)

**Can a robot adapt a known manipulation routine to a randomized scene without measuring the workpiece or the table by hand?** These eleven task-specific Python controllers use sparse wrist RGB, measured robot state and fixed robot calibration. You can inspect each decision, rerun each scene and check whether a simulator success matches the intended behavior.

**All 11 DexJoCo tasks** · 6 single-arm and 5 dual-arm · 200 test scenes per task · **74.6% native success** in the source environment. [Seven new matched comparisons](results/additional/README.md) test whether adapting a demonstration beats simply replaying it.

![Seven additional tasks in simulation](figures/additional.gif)

*Selected native successes from seeds 99900–99903. Each panel spans its own episode, normalized to a common duration. External views are for display only.*

<details>
<summary>Watch the original four tasks</summary>

![Four selected DexJoCo simulation runs with seed labels](figures/rollouts.gif)

*Selected successes from earlier simulations, each compressed to six seconds. External cameras are for display only. Numbers identify scene seeds.*

</details>

## What runs on the robot side

An explicit task name selects a Python generator. It requests views at specific steps, estimates geometry from image features and measured wrist motion, and emits a target every 20 ms of simulated time. Mouse uses visual geometry and robot feedback. The other ten each adapt a chosen demonstration. The original four programs are outlined here. See [the seven new programs](docs/added-programs.md) for the additional landmarks, feedback gains and development protocol.

| Program | Visual observations, zero-based steps | Execution |
|---|---|---|
| [Mouse](zero_setup/mouse.py) | 0, 20, 40, 50, 60, 70, 90, 100 | Triangulate wheel and pad, push with fingertip feedback. Optional [lift and tap](zero_setup/click.py). |
| [Hammer](zero_setup/hammer.py) | 0, 24, 28, 32, 36 | Align the grasp and nail separately, then search with repeated wrist-controlled strikes. |
| [Microwave](zero_setup/microwave.py) | Both wrists at 0, right at 55 | Align the food grasp, then replay the remaining transport, door and button motions. |
| [Assembly](zero_setup/assembly.py) | Both wrists at 0 and 45 | Estimate work surface and align two grasps. Fade corrections before replaying the insertion. |

This is a **fixed program baseline** inspired by [Code as Policies](https://code-as-policies.github.io/). There is no language model at runtime or natural-language task interface. Task-specific colors, geometry, timing and the robot setup are prior knowledge. We test transfer to new initial conditions within known tasks. Generalization to unseen objects, automatic program synthesis and hardware safety remain untested.

## Task performance

**[Official DexJoCo baselines](docs/dexjoco-baselines.md)** are on a separate reference page. It preserves the website scores and both paper revisions by task and randomization setting.

### Scope of the local `rand_full` study

These exploratory results describe fixed, task-specific programs. Demonstration selection and controller tuning used development scenes. The observation schedule, control timing and test episodes were not matched to the published study. The seven replay controls below are paired within this project.

### Seven new tasks with a replay control

Both variants use the same demonstration and the same 200 environment seeds per task. Replay executes the unmodified targets. The program can change visual alignment, timing and wrist feedback. Across the seven tasks, native success rose from **314/1,400 (22.4%)** to **986/1,400 (70.4%)**.

| Task | Raw replay | Program | Change in percentage points |
|---|---:|---:|---:|
| Pinch tongs | 4.5% | 100.0% | +95.5 |
| Water plant | 32.5% | 95.0% | +62.5 |
| Pick bucket | 80.0% | 82.0% | +2.0 |
| Take a photograph | 5.0% | 73.0% | +68.0 |
| Unlock iPad | 4.0% | 71.0% | +67.0 |
| Hanoi, last two moves | 10.5% | 48.5% | +38.0 |
| Fold glasses | 20.5% | 23.5% | +3.0 |

Bucket and glasses show no clear improvement over replay. **Native tongs success can count pinches before lifting.** In 30 separate paired trials, retiming the fingers improved three complete open–close–reopen cycles while lifted from 0/30 to 28/30. [Read the paired counts, scoring audit and glasses failure analysis](results/additional/README.md).

### Original four tasks

The source column below and the seven program scores above give 1,641/2,200. Each task uses two batches of 100 environment seeds. The first results column uses a separate Python environment with an installed simulator wheel. The second repeats the same seeds with a source checkout. **Do not pool the columns.** Outcomes differed for 27 of the 800 scenes.

| Simulator criterion | Installed | Source checkout |
|---|---:|---:|
| Hammer reaches nail depth | 128/200 · 64.0% | 130/200 · 65.0% |
| Mouse triggers display and stays on pad | 173/200 · 86.5% | 176/200 · 88.0% |
| Food inside, door closed, button touched | 176/200 · 88.0% | 174/200 · 87.0% |
| Peg contacts socket bottom for 30 steps | 177/200 · 88.5% | 175/200 · 87.5% |

### A mouse can pass by sliding in with the button already down

We changed only the final push to add periodic finger lifts, then compared both policies on 100 other matched seeds. The stricter event requires a new press after entering the pad and a release of that press while staying on it.

| Installed environment | Native success | New press on pad | Press then release on pad |
|---|---:|---:|---:|
| Push | 90/100 | 4/100 | 0/100 |
| Lift and tap | 96/100 | 92/100 | 44/100 |

Pairing uses scene seeds. Independently rendered images can differ. The simulator can end the trial before a release. These are **observed events before termination**, and repeated taps can qualify. [See the audit](docs/review.md) for the controls, paired changes and other ways a score can be misleading.

## Quick start

Linux, Python 3.11 and a working OpenGL/EGL setup for simulation. Run the following in a terminal.

```bash
git clone https://github.com/919095356/dexjoco-programmatic-policies.git
cd dexjoco-programmatic-policies
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e '.[dev]'
bash scripts/check.sh                 # tests, lint, recompute scores from CSVs
```

A single mouse scene requires no demonstrations.

```bash
python -m pip install -e '.[sim]' -c constraints.txt
export MUJOCO_GL=egl
python -m zero_setup.evaluate --tasks mouse --start 99500 --mouse-mode click --output runs/tap
```

After installing the simulator above, choose either or both studies.

```bash
python -m pip install -e '.[data]' -c constraints.txt
python -m zero_setup.prepare           # 11 verified files, about 1.11 GB
WORKERS=2 bash scripts/reproduce.sh    # original four + paired mouse, 1,000 episodes

# Additional seven programs and matched raw replay, 2,800 episodes
python -m zero_setup.prepare --tasks water ipad bucket glasses tongs photo hanoi  # 2.22 GB
WORKERS=2 bash scripts/reproduce_additional.sh
```

Both scripts resume verified trials. See `runs/reproduction/{main,mouse}.csv` and `runs/additional/summary/pairs.csv`. Run `python -m scripts.report_suite` to check the published eleven-task scores without simulation. [Configuration, local data, exact seeds and troubleshooting](docs/reproduction.md).

## Controller interface

```python
from zero_setup.controller import Controller

policy = Controller("mouse", mouse_mode="push")  # one instance per episode
# Each control tick, using your own synchronized sensor adapter:
views = {name: read_rgb(name) for name in policy.needs()}
target = policy.command(robot_state, views)
```

- **Inputs.** Per arm, TCP position in meters, unit quaternion `wxyz` and 16 finger angles in radians. Dual state packs right pose, left pose, right hand, left hand (46 values). Images are `640 × 640 × 3` RGB `uint8`. Pass `{}` on ticks without a request.
- **Output.** 22 absolute targets per arm, right first. Each block contains XYZ in meters, a 3D rotation vector in radians and 16 finger angles. [The adapter](zero_setup/sim.py) converts targets to DexJoCo quaternions. When the generator ends, the controller holds its last command.
- **Boundary.** Evaluation reads simulator events for scoring. [The controller](zero_setup/controller.py) receives no object state, contact flags, rewards, seeds or external views. This is an auditable interface within one Python process.

**Simulation only.** Large target jumps occur. There are no hardware speed, force or collision safeguards. Do not stream these commands to a physical robot.

## Use and attribution

[MIT license](LICENSE) for this project's code. Simulations and the preview use [DexJoCo](https://github.com/brave-eai/dexjoco) ([notice](docs/DexJoCo-LICENSE)). [Demonstrations](docs/data.md) are fetched separately from the [DexJoCo LeRobot dataset](https://huggingface.co/datasets/DexJoCo/DexJoCo-Datasets-LeRobot). This is an independent research project. Please cite the [software](CITATION.cff) and the upstream [benchmark](https://dexjoco.github.io/) when using these results.
