# 用程序控制灵巧手完成四项 DexJoCo 操作

[English](README.md) · [逐项算法](docs/policies.md) · [数据与模板](docs/data.md) · [复现配置](docs/reproduction.md) · [逐局结果](results/README.md) · [科研审查](docs/review.md)

**已知要做什么，换一个随机工位，机器人能否不靠人工量桌高、量工件和标像素，自己调整已有动作？** 本仓库给出四个可读、可执行的 Python 策略。鼠标通过多视角几何规划动作。其余三项各用一条预先筛选的示教，把本次观测与示教对齐。

![四个任务的历史成功样例，数字为环境种子](figures/rollouts.gif)

*选自早期仿真成功录像，各自压缩到 6 秒。画面中的外部视角只用于展示，左上方是任务，右上方是环境种子。*

## 1. 这里的 Code as Policy 是什么

[Code as Policies](https://code-as-policies.github.io/) 研究了用语言模型生成机器人程序。这里研究已经写好的程序能做到哪一步。调用者指定任务，部署时直接执行固定程序，不调用语言模型，不训练神经网络，也不解析自由文本。这个实验能检验**已知任务在新初态下免现场测量**，无法证明面对陌生任务的零样本能力。

```mermaid
flowchart LR
    A["离线示教与固定手眼标定"] --> B["参考图像、几何与动作模板"]
    C["指定任务、实测本体与按需腕图"] --> D["估计当前几何"]
    D --> E["修正示教或直接规划"]
    B -->|"敲钉、微波炉、装配"| E
    E --> F["逐步输出绝对目标"]
    F --> G["DexJoCo 仿真"]
    G -->|"下一步本体与按需腕图"| C
    G --> H["独立判分与事件记录"]
```

[控制器](zero_setup/controller.py)每回合创建一次。任务程序用 Python 生成器保存执行进度，每次 `yield` 产生一个控制周期的目标。图像只在规定的时刻更新。**每步都收本体，具体策略只在需要的阶段使用反馈。** 微波炉和装配后半程依赖开环执行。

| 任务 | 腕相机取图步，从 0 开始 | 估计什么，怎么执行 |
|---|---|---|
| [点击鼠标](zero_setup/mouse.py) | 0、20、40、50、60、70、90、100 | 移动手腕得到视差，估计紫色垫心和深色滚轮位置。用中指正运动学反馈推移，可选[抬指轻敲](zero_setup/click.py)。无示教。 |
| [敲钉子](zero_setup/hammer.py) | 0、24、28、32、36 | 第 5 号示教。分别修正锤柄抓取和钉帽目标，然后根据腕位反馈沿螺旋最多试击 16 次。 |
| [双臂微波炉](zero_setup/microwave.py) | 双腕 0，右腕 55 | 第 32 号示教。左图估高度变化，右图定位食物并修正右手抓取，随后按模板搬运、关门、触碰开关。 |
| [双臂装配](zero_setup/assembly.py) | 双腕 0、45 | 第 62 号示教。主动移动后估计工作面，分别对齐两次抓取，逐渐撤去修正，按示教完成双手配合。 |

**先验从哪里来？** 机器人尺寸、相机内参和手眼标定已知。程序利用水平面、特定颜色、形状和初始视野等假设。敲钉子、微波炉、装配的示教分别从 8、55、10 条候选中利用开发场景成绩筛选。每项最终只加载一条，开发预算高于一条示教。详见[筛选记录说明](docs/reproduction.md#development-data-and-selection)。

## 2. 程序的输入与输出

```python
from zero_setup.controller import Controller

policy = Controller("mouse", mouse_mode="push")  # 每回合新建
# 下列两行每个控制周期调用。由传感器适配器提供 read_rgb 和 robot_state。
views = {name: read_rgb(name) for name in policy.needs()}
target = policy.command(robot_state, views)
```

| 信号 | 单臂 | 双臂 |
|---|---|---|
| 实测本体 | 23 维，位置 3、四元数 wxyz 4、手指角 16 | 46 维，右腕位姿、左腕位姿、右手角、左手角 |
| 同步腕图 | `wrist` | 按需请求 `wrist_left` 和 `wrist_right` |
| 绝对控制目标 | 22 维，位置 3、旋转向量 3、手指角 16 | 44 维，右臂手整块 22 在前，左臂手整块 22 在后 |

位置用米，角度用弧度。腕图为 `640×640×3` 的 `uint8` RGB，无请求时传空字典。仿真每步 20 ms。程序结束后保持最后一个绝对目标，直到环境终止或超时。使用[仿真适配器](zero_setup/sim.py)将旋转向量转换为四元数。评估器在重置前限制本体字段，只把机器人状态和指定腕图的副本交给策略。物体位姿、碰撞、按键状态、种子、外部图像、奖励和成败均不进入控制器。

## 3. 复测结果

按 DexJoCo 的 `rand_full` 开启视觉及场景随机化，关闭动力学随机化。每项 99000–99099、99300–99399 各 100 局。两列使用相同种子，分别在独立 Python 环境安装仿真包和直接使用源码时复跑。**这两列不能合成每任务 400 个独立初态，也不用于给两个算法排名。**

| 任务与仿真判据 | 独立安装，主结果 | 源码环境复跑 | 相同种子下成败不同 |
|---|---:|---:|---:|
| 敲钉子，模拟钉深达标 | 128/200 · **64.0%** | 130/200 · 65.0% | 6/200 |
| 鼠标，触发蓝屏并保持在垫内 | 173/200 · **86.5%** | 176/200 · 88.0% | 17/200 |
| 微波炉，食物在内、门关好且接触按钮 | 176/200 · **88.0%** | 174/200 · 87.0% | 2/200 |
| 装配，销与孔底连续接触 30 步 | 177/200 · **88.5%** | 175/200 · 87.5% | 2/200 |

### 鼠标明明成功，为什么还要改动作？

在主结果的 173 个成功回合中，**160 个在首次满足“垫上且按下”之前一帧已经按住了左键**。原生规则允许一路按着滑进垫子。我们保留原生判分，另记两个动作事件。先要求前后两帧都在垫内，按键从松开变为按下。再要求同一次按压在持续位于垫内期间释放。

策略改动只发生在推移末段。当剩余距离不超过视觉估计垫半径的 1.30 倍时，按 5 步抬指、5 步落指循环推进。开发用 97500–97519，另外在 **99500–99599 同一组 100 个新种子**上比较。

| 主环境，每种 100 局 | 原生成功 | 垫内新按下 | 垫内新按下再释放 |
|---|---:|---:|---:|
| 持续推移 `push` | 90% | 4% | 0% |
| 抬指轻敲 `click` | 96% | 92% | 44% |

同种子配对后原生成功增加 8 局、损失 2 局。完整按放事件增加 44 局、损失 0 局。源码环境复跑的完整按放比例为 1% 和 42%。不同运行的输入像素有差异。这里只统计环境终止前实际观测到的事件，可能漏掉后续释放，也允许多次敲击。**这些结果支持改进动作判据，单次有意点击的可靠率仍未知。**

## 4. 从零复现

参考环境为 Linux x86-64、Python 3.11、MuJoCo 3.4.0、可用的 NVIDIA EGL。只核算仓库成绩无需渲染器。

```bash
git clone https://github.com/919095356/dexjoco-programmatic-policies.git
cd dexjoco-programmatic-policies
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e '.[dev]'
bash scripts/check.sh
```

先复跑一个鼠标场景，无需下载示教。

```bash
python -m pip install -e '.[sim]' -c constraints.txt
export MUJOCO_GL=egl
python -m zero_setup.evaluate --tasks mouse --mouse-mode click --start 99500 --output runs/tap
python -m zero_setup.summary --runs runs/tap
```

再运行完整对照。示教准备按[固定清单](docs/data.md)下载并校验 11 个分片，约 1.11 GB。有原始数据可给 `prepare` 增加 `--data /path/to/dexjoco_lerobot_datasets_rand_full`。

```bash
python -m pip install -e '.[data]' -c constraints.txt
python -m zero_setup.prepare
WORKERS=2 bash scripts/reproduce.sh
```

脚本执行 800 局主实验和 200 局鼠标对照。中断后重复同一命令，会校验并跳过已完成记录。逐局 JSON 和汇总 `main.csv`、`mouse.csv` 位于 `runs/reproduction/`。仓库自带的 [results](results/README.md) 是两套环境的已完成记录。详见[运行参数](docs/reproduction.md)。

## 5. 机器人研究者会追问什么？

- **传感器是否现实可得？** 输入类型可由真实传感器提供。仿真提供理想同步和标定，未验证标定漂移、成像延迟或遮挡变化。建议先测手眼误差和视觉延迟。
- **装配是否具备接触纠偏能力？** 177 局成功中 112 局在保持末条命令期间才通过，19 局在该阶段首次触底。大部分已经触底的回合仍需累计满足 30 步要求。现有程序不会根据力或滑移重新对准。
- **命令能直接上实机吗？** 敲钉和鼠标的单局最大位置目标跳变中位数约 338 mm 和 283 mm。这是相邻指令差，实际腕部会滞后。未验证限速、限力、碰撞保护和急停，**仅供仿真研究，禁止直接执行于实机**。
- **怎样开展下一步研究？** 固定同一条示教和同一批初态，分别关闭视觉修正、引入轨迹约束、加入抓取后复检。除原生成功率外同时报告接触顺序、目标跳变、失败恢复和完成时间。[审查与修改依据](docs/review.md)

本项目独立维护，代码采用 [MIT](LICENSE)。仿真与展示画面源自 [DexJoCo](https://github.com/brave-eai/dexjoco)（[许可](docs/DexJoCo-LICENSE)）。[示教数据](https://huggingface.co/datasets/DexJoCo/DexJoCo-Datasets-LeRobot)单独获取。引用时请注明[本代码](CITATION.cff)和[上游基准](https://dexjoco.github.io/)。
