# DexJoCo 程序化操作策略

[English](README.md) · [中文实验导读](docs/eleven-tasks.zh-CN.md) · [控制器详解](docs/policies.md) · [复现指南](docs/reproduction.md) · [逐局记录](results/README.md) · [判分规则](docs/review.md)

只靠腕部相机、本体感知和 Python 程序，机器人可以完成哪些灵巧操作？本仓库实现了 [DexJoCo MuJoCo 基准](https://dexjoco.github.io/)的 **11 项任务**。控制器在指定时刻读取腕部图像，定位操作所需的几何特征，再以 **50 Hz** 为每只手臂输出腕部位姿和 16 个手指关节目标。

![11 项任务的仿真轨迹、场景种子与原生判分](figures/tasks.gif)

*演示使用独立种子 99900–99903。各画面从回合开始到结束按相同播放时长展示，不能据此比较动作速度。外部相机只用于展示。*

## 11 项任务的结果

在 `rand_full` 随机化下，程序共成功 **1,641/2,200 局，平均成功率 74.6%**。每项使用相同的 200 个环境种子，按 DexJoCo 原生规则判分。点击任务名可进入对应策略源码。

| 任务 | 臂数 | 程序如何定位和修正动作 | 成功局数 | 成功率 |
|---|:---:|---|---:|---:|
| [点击鼠标](zero_setup/mouse.py) | 1 | 三角定位滚轮和垫心，反馈控制指尖推移 | 176/200 | 88.0% |
| [敲钉子](zero_setup/hammer.py) | 1 | 对齐锤柄抓取位置，在钉帽周围搜索敲击 | 130/200 | 65.0% |
| [浇花](zero_setup/water.py) | 1 | 定位喷头，平移抓取轨迹 | 190/200 | 95.0% |
| [装盒提桶](zero_setup/bucket.py) | 1 | 定位食品盒标签，修正抓取与转运 | 164/200 | 82.0% |
| [折叠眼镜](zero_setup/glasses.py) | 1 | 根据右镜框开口修正位置和偏航 | 47/200 | 23.5% |
| [捏合夹钳](zero_setup/tongs.py) | 1 | 定位转轴，用实测腕部位置修正接近动作 | 200/200 | 100.0% |
| [双臂微波炉](zero_setup/microwave.py) | 2 | 匹配食物位置与朝向，协调搬运、关门和按键 | 174/200 | 87.0% |
| [双臂装配](zero_setup/assembly.py) | 2 | 估计工作面高度，分别对齐销和孔座的抓取位置 | 175/200 | 87.5% |
| [双臂解锁 iPad](zero_setup/ipad.py) | 2 | 定位平板边框，拿起后拟合键盘网格 | 142/200 | 71.0% |
| [双臂拍照](zero_setup/photo.py) | 2 | 三角定位相机握柄与拍摄目标 | 146/200 | 73.0% |
| [双臂汉诺塔](zero_setup/hanoi.py) | 2 | 用静止圆盘校正最后两步搬运轨迹 | 97/200 | 48.5% |

[成绩表 CSV](results/scorecard.csv) · [完整 2,200 局 CSV](results/episodes.csv) · [原样回放对照](results/controls/README.md) · [DexJoCo 官方基准](docs/dexjoco-baselines.md)

**成功率衡量了什么？** 鼠标可能在进入垫子前已按下，夹钳可能在抬起前已完成捏合计数。[判分说明](docs/review.md)列出每个任务的条件，并用独立试验检查更严格的操作要求。官方基准的训练、观测和评估协议不同，[单独列出供查阅](docs/dexjoco-baselines.md)。

## 从视觉观测到机器人动作

1. **观测**　任务名选择控制程序。每 20 ms 读取实测本体状态，按任务需要获取 640 × 640 的腕部 RGB。
2. **定位**　利用颜色、边缘、运动视差和模板匹配，估计抓取轴、工作面高度或按键位置。物体真值、接触事件、奖励和种子只留在评估端。
3. **执行**　直接规划动作，或以一条选定示教为参考修正腕部轨迹、时序与手型。程序结束后保持最后一个目标。

这个项目借鉴了 [Code as Policies](https://code-as-policies.github.io/) 的思路。每项任务使用人工编写的 Python 程序，运行时无需语言模型。已知条件包括任务类别、机械结构、手眼标定和可辨识的外观特征。开发时使用仿真场景[选择示教和调整参数](docs/data.md)，当前实验考察同一任务在不同场景初态下的表现。

## 快速复现

使用 Linux 和 Python 3.11。单独核验已发布成绩无需下载示教，也无需仿真器或 GPU。

```bash
git clone https://github.com/Mason91909/dexjoco-programmatic-policies.git
cd dexjoco-programmatic-policies
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e '.[dev]'
python -m scripts.scorecard
```

要运行仿真，安装固定版本的依赖并配置 EGL。首次生成模板约需下载 3.34 GB 公开示教分片。

```bash
python -m pip install -e '.[sim,data,dev]' -c constraints.txt
export MUJOCO_GL=egl
WORKERS=2 bash scripts/reproduce.sh --smoke     # 每项一局，检查完整流程
WORKERS=2 bash scripts/reproduce.sh             # 全部 2,200 局
```

结果写到 `runs/reproduction/scorecard.csv` 和 `episodes.csv`。重复执行同一命令会校验并跳过已完成的回合。使用本地数据、导出对照结果和生成动图的操作见[复现指南](docs/reproduction.md)。

## 控制接口

```python
from zero_setup.controller import Controller

policy = Controller("assembly")  # 先准备模板，每个回合创建一个实例
# 每个控制周期由调用方提供同步的本体状态和指定视角的 RGB
views = {name: read_rgb(name) for name in policy.needs()}
target = policy.command(robot_state, views)
```

| 每臂数据 | 变量顺序 |
|---|---|
| 23 维实测状态 | 位置 XYZ（米）、四元数 `wxyz`、16 维手指关节角（弧度） |
| 22 维绝对目标 | 位置 XYZ（米）、旋转向量（弧度）、16 维手指关节角（弧度） |

双臂状态按右腕、左腕、右手、左手排列，动作按右臂手 22 维、左臂手 22 维排列。[接口细节与观测时刻](docs/policies.md)

**仅用于仿真。** 部分目标指令存在较大跳变，尚未加入实机所需的速度、碰撞和力保护。

[MIT 许可](LICENSE) · [引用](CITATION.cff) · [贡献说明](CONTRIBUTING.md) · [DexJoCo 声明](docs/DexJoCo-LICENSE) · [公开示教](https://huggingface.co/datasets/DexJoCo/DexJoCo-Datasets-LeRobot)
