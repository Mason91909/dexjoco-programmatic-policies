# Native success and task behavior

[Primary records](../results/episodes.csv) · [Controlled checks](../results/controls/README.md) · [Policy inputs](policies.md)

These rules come from [DexJoCo `8d23b0f`](https://github.com/brave-eai/dexjoco/tree/8d23b0fab23b17a58c4b55f3942e17013aaf8267/configs/rand_full). A control step spans [ten 2 ms physics updates](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco/sim/mujoco_gym_env.py#L19-L38). The limits below are in control steps. Success ends the episode immediately. Water, iPad and Hanoi also have early failure conditions.

| Key | Native task and scoring code | Arms | Limit | Required consecutive steps |
|---|---|---:|---:|---:|
| `mouse` | [click_mouse](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco/sim/envs/panda_click_mouse_env.py#L592-L645) | 1 | 1,200 | 10 |
| `hammer` | [hammer_nail](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco/sim/envs/panda_hammer_nail_env.py#L600-L649) | 1 | 1,000 | 1 |
| `water` | [water_plant](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco/sim/envs/panda_water_plant_env.py#L510-L575) | 1 | 1,000 | 30 |
| `bucket` | [pick_bucket](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco/sim/envs/panda_pick_bucket_env.py#L570-L597) | 1 | 1,200 | 1 |
| `glasses` | [fold_glasses](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco/sim/envs/panda_fold_glasses_env.py#L493-L564) | 1 | 1,200 | 50 |
| `tongs` | [pinch_tongs](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco/sim/envs/panda_pinch_tongs_env.py#L568-L605) | 1 | 1,000 | 30 |
| `microwave` | [bimanual_microwave_cook](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco/sim/envs/panda_bimanual_microwave_cook_env.py#L592-L607) | 2 | 1,100 | 1 |
| `assembly` | [bimanual_assembly](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco/sim/envs/panda_bimanual_assembly_env.py#L550-L575) | 2 | 1,500 | 30 |
| `ipad` | [bimanual_unlock_ipad](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco/sim/envs/panda_bimanual_unlock_ipad_env.py#L786-L850) | 2 | 1,200 | 10 |
| `photo` | [bimanual_photograph](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco/sim/envs/panda_bimanual_photograph_env.py#L856-L927) | 2 | 1,000 | 1 |
| `hanoi` | [bimanual_hanoi](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco/sim/envs/panda_bimanual_hanoi_env.py#L688-L846) | 2 | 1,500 | 20 |

## What counts

- **Mouse.** A button displacement above threshold while on the pad turns the display blue. The mouse must stay on the pad with the display blue for ten consecutive samples. Entry with the button already down can qualify.
- **Hammer.** Reach the configured nail depth. Hammer contact with sufficient downward speed increments a scripted depth. The test does not measure impact energy or deformation.
- **Water.** The trigger latches above 0.34 rad and releases below 0.25 rad. While latched, the sprayer's `ref_point` must stay within 20 cm horizontally and ±20 cm vertically of the plant origin. One latched sample outside that cylinder fails immediately. Releasing inside resets the 30-step count. The score measures geometry and trigger state, without simulating water delivery.
- **Bucket.** The boxed food's body origin must lie inside the world-axis-aligned bounds of eight bucket sites. Each of the four bottom sites must rise at least 15 cm from its reset height. One qualifying sample suffices, even if part of the box protrudes.
- **Glasses.** Both hinges must exceed 1.1 rad. Relative to the case origin, the glasses' body origin must stay within ±145 mm in world X and Y and between −45 and +27.5 mm in Z. The test ignores case yaw and release. The [configured count is 50](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco/sim/envs/panda_fold_glasses_env.py#L193) despite a comment saying 10.
- **Tongs.** A joint angle ≥ 0.10 rad arms the counter. A subsequent angle ≤ −0.07 rad adds one pinch and clears that flag. Once the count reaches three, the tongs position sensor must stay at least 10 cm above the tabletop for 30 steps. Pinches made before lifting count.
- **Microwave.** The food must be inside, the door angle magnitude below 0.01 rad and the start button in contact. The scorer does not require heating or sustained pressure.
- **Assembly.** Keep the peg in contact with the socket bottom for 30 consecutive samples. The score does not measure insertion force or retention after release.
- **iPad.** New contacts between digit buttons and [right fingertips](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco/sim/envs/panda_bimanual_unlock_ipad_env.py#L385-L390) must enter 1 → 2 → 3. Simultaneous new contacts are processed in geometry-ID order. A wrong digit fails immediately. The screen must remain [unlocked for 10 steps](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco/sim/envs/panda_bimanual_unlock_ipad_env.py#L942-L951). No lift or left-hand grasp is required.
- **Photo.** In one sample, the camera's viewing site must lie within the target cylinder (16 cm radius, 10 cm half-height), its Z axis must be within 10° of world +X, and the shutter must contact a geometry outside the camera. The score checks neither hand assignment nor image quality.
- **Hanoi.** [Reset selects the final two moves](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco/sim/envs/panda_bimanual_hanoi_env.py#L360-L364). Small, medium and large start on A, B and C respectively. Stack all three on C, largest at the bottom. Each disk center must be within 40 mm horizontally of C and 12 mm vertically of its expected height, with six-component velocity norm ≤ 0.35. Ten consecutive samples of the same illegal condition end the trial. A settled larger disk on a smaller one is illegal. When all disks are static, an off-post disk at or below 60 mm above the base top is also illegal. The scorer allows any hand assignment or move sequence.

## Evaluation boundary

[The adapter](../zero_setup/sim.py) uses `randomize=True` and `randomize_dynamics=False`. [`rand_full`](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/README.md#L377-L384) adds lighting, tabletop texture and external camera changes to scene placement variation. Policies can request only 640 × 640 wrist RGB. They receive measured TCP pose and 16 finger angles per arm. The [native wrapper](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco/tasks/policy_wrappers.py#L5-L74) takes absolute quaternion targets converted from each 22-value command. Dual-arm state and native action order is right pose, left pose, right fingers, left fingers.

Use `info["succeed"]` from the terminating step. Calling a success helper a second time can advance counters, including through [the iPad status getter](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco/sim/envs/panda_bimanual_unlock_ipad_env.py#L964-L975). Task flags and object sensors belong to the evaluator only.

## Does the score capture the intended movement?

The following checks use simulator events for evaluation only. The controller cannot query the events. All diagnostic episodes are kept out of the main success table.

| Task | What needs checking | Observed evidence |
|---|---|---|
| [Mouse](../results/controls/README.md) | Did a new press and release occur on the pad? | A button was already down just before the first on-pad down sample in 159 of 176 native passes. |
| [Tongs](../results/controls/tongs-timing.csv) | Were three full open–close–reopen cycles completed while lifted? | On matched scenes the original timing achieved 0/30 strict passes and the retimed fingers achieved 28/30. |
| [Glasses](../results/controls/glasses-audit.csv) | Did folding coincide with placement? | In 40 trials, 23 folded and 20 reached the case bounds. Only 13 met both at once and 12 held long enough. |
| [Assembly](../results/main.csv) | Did contact begin only after the last command was held? | In an installation check, 112/177 successes ended during the hold. Only 19 of those first contacted the bottom during the hold. |

### Assumptions and limits

- The [controller input tests](../tests/test_evaluation.py) reject extra state and unrequested views. Diagnostics and policies share a process. This protects against accidental input leakage, not malicious code.
- The camera mount, wrist calibration and robot geometry are fixed. Timing, colors and appearance assumptions are task dependent. [Development choices](data.md) used simulator outcomes.
- Consecutive requested targets can jump by hundreds of millimeters. Physical movement can be smaller. No hardware speed, force or collision protection has been tested.
- Some rendered pixels and action sequences differ across repeat runs on nominally identical seeds. See the [reproducibility checks](../results/README.md).
