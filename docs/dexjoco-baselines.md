# DexJoCo 官方基准 · Published baselines

仅收录 DexJoCo 团队公布的 MuJoCo 十一任务结果。官网与论文的数字按来源分开保留，供查阅与引用。本页不包含本仓库的实验分数或跨项目排名。

Reference data from the original 11-task MuJoCo benchmark. The website and paper revisions are identified separately. These are the authors’ reported results. No local policies enter these tables.

## 官网汇总 · Project website

[DexJoCo 官网的 Policy evaluation](https://dexjoco.github.io/#evaluation) 展示以下五个成功率，核对日期为 2026-12-22。官网图中没有单列随机化条件，五个数字均与[论文 v1 表 2](https://arxiv.org/html/2605.16257v1#S4.T2) 的 `rand_obj` 平均行一致。

| DP-Transformer | DP-CNN | ACT | π0.5 | GR00T-N1.5 |
|---:|---:|---:|---:|---:|
| 50.4% | 47.6% | 35.5% | 52.5% | 40.2% |

**引用时请注明版本。** 官网的 π0.5 为 52.5%。[论文 v2 表 II](https://arxiv.org/html/2605.16257v2#S3.T2) 更新了 π0.5 的双臂任务结果，报告的 `rand_obj` 平均为 54.1%。下方先列出与官网汇总相符的 v1，后附 v2。两版都保留原文平均行。

The website scores match the v1 object-randomized averages. For π0.5 the site shows 52.5%, while v2 reports 54.1% for that setting. Cite the revision used. [Download both tables with standard deviations](dexjoco-paper-baselines.csv).

## 如何读表 · Protocol

- `rand_obj` 随机化物体摆放和桌高。Object positions and table height vary.
- `rand_full` 进一步改变第三人称相机位姿、光照和桌面纹理。External camera pose, lighting and tabletop texture also vary.
- [论文实验设置](https://arxiv.org/html/2605.16257v2#S4)为每任务 100 条人类示教。每个模型、任务和随机化条件训练一次，3 个评估种子各 50 局，共 150 局。两种条件分别训练，表中单位为 %。标准差见 [CSV](dexjoco-paper-baselines.csv)。
- Each task has 100 demonstrations. Each model is trained once per task and setting and evaluated with three seeds of 50 episodes each. The tables show mean success in percent. The CSV retains the reported standard deviations in percentage points.

## 论文 v1 · [2026-05-15, Table 2](https://arxiv.org/html/2605.16257v1#S4.T2)

### v1 · `rand_obj` · 成功率 / Success (%)

| 任务 / Task | DP-Transformer | DP-CNN | ACT | π0.5 | GR00T-N1.5 |
|---|---:|---:|---:|---:|---:|
| 敲钉子 · Hammer Nail | 81.3 | 58.7 | 50.0 | 84.7 | 67.3 |
| 点击鼠标 · Click Mouse | 62.0 | 74.0 | 61.3 | 64.7 | 85.3 |
| 装盒提桶 · Pick Bucket | 83.3 | 70.0 | 64.0 | 84.0 | 72.0 |
| 夹钳开合 · Pinch Tongs | 22.7 | 57.3 | 31.3 | 24.0 | 12.7 |
| 折眼镜入盒 · Fold Glasses | 53.3 | 54.0 | 47.3 | 72.0 | 27.3 |
| 浇花 · Water Plant | 84.0 | 63.3 | 47.3 | 88.7 | 72.7 |
| 双臂解锁 iPad · Unlock iPad | 8.0 | 52.0 | 9.3 | 12.0 | 12.7 |
| 双臂汉诺塔 · Hanoi | 24.7 | 12.7 | 6.0 | 15.3 | 0.7 |
| 双臂装配 · Assembly | 4.7 | 3.3 | 0.0 | 5.3 | 0.7 |
| 双臂微波炉 · Microwave | 73.3 | 54.0 | 66.0 | 70.0 | 50.7 |
| 双臂拍照 · Photograph | 56.7 | 24.0 | 7.3 | 56.7 | 40.7 |
| 十一项平均 · Average | 50.4 | 47.6 | 35.5 | 52.5 | 40.2 |

### v1 · `rand_full` · 成功率 / Success (%)

| 任务 / Task | DP-Transformer | DP-CNN | ACT | π0.5 | GR00T-N1.5 |
|---|---:|---:|---:|---:|---:|
| 敲钉子 · Hammer Nail | 18.7 | 19.3 | 22.7 | 17.3 | 38.7 |
| 点击鼠标 · Click Mouse | 25.3 | 34.7 | 48.7 | 54.7 | 74.0 |
| 装盒提桶 · Pick Bucket | 58.7 | 68.0 | 36.0 | 78.7 | 69.3 |
| 夹钳开合 · Pinch Tongs | 18.7 | 28.7 | 23.3 | 18.7 | 5.3 |
| 折眼镜入盒 · Fold Glasses | 11.3 | 15.3 | 7.3 | 39.3 | 20.7 |
| 浇花 · Water Plant | 56.0 | 54.0 | 52.7 | 75.3 | 66.0 |
| 双臂解锁 iPad · Unlock iPad | 2.0 | 12.0 | 0.7 | 0.0 | 0.0 |
| 双臂汉诺塔 · Hanoi | 0.7 | 9.3 | 4.7 | 15.3 | 0.0 |
| 双臂装配 · Assembly | 0.0 | 0.0 | 0.0 | 0.0 | 1.3 |
| 双臂微波炉 · Microwave | 21.3 | 62.7 | 50.0 | 54.7 | 42.0 |
| 双臂拍照 · Photograph | 7.3 | 8.7 | 3.3 | 21.3 | 18.7 |
| 十一项平均 · Average | 20.0 | 28.4 | 22.7 | 34.1 | 30.5 |

## 论文 v2 · [2026-09-22, Table II](https://arxiv.org/html/2605.16257v2#S3.T2)

### v2 · `rand_obj` · 成功率 / Success (%)

| 任务 / Task | DP-Transformer | DP-CNN | ACT | π0.5 | GR00T-N1.5 |
|---|---:|---:|---:|---:|---:|
| 敲钉子 · Hammer Nail | 81.3 | 58.7 | 50.0 | 84.7 | 67.3 |
| 点击鼠标 · Click Mouse | 62.0 | 74.0 | 61.3 | 64.7 | 85.3 |
| 装盒提桶 · Pick Bucket | 83.3 | 70.0 | 64.0 | 84.0 | 72.0 |
| 夹钳开合 · Pinch Tongs | 22.7 | 57.3 | 31.3 | 24.0 | 12.7 |
| 折眼镜入盒 · Fold Glasses | 53.3 | 54.0 | 47.3 | 72.0 | 27.3 |
| 浇花 · Water Plant | 84.0 | 63.3 | 47.3 | 88.7 | 72.7 |
| 双臂解锁 iPad · Unlock iPad | 8.0 | 52.0 | 9.3 | 36.0 | 12.7 |
| 双臂汉诺塔 · Hanoi | 24.7 | 12.7 | 6.0 | 23.3 | 0.7 |
| 双臂装配 · Assembly | 4.7 | 3.3 | 0.0 | 2.7 | 0.7 |
| 双臂微波炉 · Microwave | 73.3 | 54.0 | 66.0 | 60.0 | 50.7 |
| 双臂拍照 · Photograph | 56.7 | 24.0 | 7.3 | 54.7 | 40.7 |
| 十一项平均 · Average | 50.4 | 47.6 | 35.5 | 54.1 | 40.2 |

### v2 · `rand_full` · 成功率 / Success (%)

| 任务 / Task | DP-Transformer | DP-CNN | ACT | π0.5 | GR00T-N1.5 |
|---|---:|---:|---:|---:|---:|
| 敲钉子 · Hammer Nail | 18.7 | 19.3 | 22.7 | 17.3 | 38.7 |
| 点击鼠标 · Click Mouse | 25.3 | 34.7 | 48.7 | 54.7 | 74.0 |
| 装盒提桶 · Pick Bucket | 58.7 | 68.0 | 36.0 | 78.7 | 69.3 |
| 夹钳开合 · Pinch Tongs | 18.7 | 28.7 | 23.3 | 18.7 | 5.3 |
| 折眼镜入盒 · Fold Glasses | 11.3 | 15.3 | 7.3 | 39.3 | 20.7 |
| 浇花 · Water Plant | 56.0 | 54.0 | 52.7 | 75.3 | 66.0 |
| 双臂解锁 iPad · Unlock iPad | 2.0 | 12.0 | 0.7 | 32.7 | 0.0 |
| 双臂汉诺塔 · Hanoi | 0.7 | 9.3 | 4.7 | 33.3 | 0.0 |
| 双臂装配 · Assembly | 0.0 | 0.0 | 0.0 | 0.7 | 1.3 |
| 双臂微波炉 · Microwave | 21.3 | 62.7 | 50.0 | 69.3 | 42.0 |
| 双臂拍照 · Photograph | 7.3 | 8.7 | 3.3 | 23.3 | 18.7 |
| 十一项平均 · Average | 20.0 | 28.4 | 22.7 | 40.3 | 30.5 |

数据出处 · Hanwen Wang et al., [DexJoCo, arXiv:2605.16257](https://arxiv.org/abs/2605.16257).
