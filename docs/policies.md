# From wrist images to actions

[Results](../results/README.md) · [Demonstration choices](data.md) · [Native scoring](review.md)

Task programs share one sensor interface and one execution loop. A generator can plan directly from landmarks, modify a stored trajectory or use position feedback during motion. It sees a new image only when requested.

## Control interface and timing

Create a fresh [`Controller`](../zero_setup/controller.py) per episode. Call `needs()` before each `command(state, images)` and supply exactly those views. Step 0 uses the reset observation. Step 55 uses the observation after 55 commands. A step spans 20 ms of simulated time in the [pinned DexJoCo environments](https://github.com/brave-eai/dexjoco/tree/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco/sim/envs).

| Signal | Single arm | Two arms, in array order |
|---|---|---|
| Measured state at every step | TCP pose, 16 finger angles (23 values) | Right pose, left pose, right fingers, left fingers (46) |
| Absolute command at every step | XYZ, rotation vector, 16 finger targets (22 values) | Complete right command, then complete left command (44) |

A tool center point (TCP) pose contains XYZ in meters and a unit quaternion in `wxyz` order. Rotation vectors and finger angles use radians. The [simulator adapter](../zero_setup/sim.py) converts each target rotation vector to a quaternion and groups both poses before the finger targets. The robot can lag behind these targets.

| Controller | Online wrist RGB requests, zero-based control steps | Visual landmarks |
|---|---|---|
| [Mouse](../zero_setup/mouse.py) | 0, 20, 40, 50, 60, 70, 90, 100 | Pad and wheel |
| [Hammer](../zero_setup/hammer.py) | 0, 24, 28, 32, 36 | Handle and nail |
| [Water](../zero_setup/water.py) | 0, 24–45 every 3 | Sprayer |
| [Bucket](../zero_setup/bucket.py) | 0, 28–43 every 3 | Box label |
| [Glasses](../zero_setup/glasses.py) | 0, 26–41 every 3 | Lens opening |
| [Tongs](../zero_setup/tongs.py) | 0, 12–42 every 6 | Pivot |
| [Microwave](../zero_setup/microwave.py) | Both at 0, right at 55 | Food and height reference |
| [Assembly](../zero_setup/assembly.py) | Both at 0 and 45 | Table edge, peg and socket |
| [iPad](../zero_setup/ipad.py) | Both at 0, left 12–36 every 4, right 150–170 every 5 | Bezel and key grid |
| [Photo](../zero_setup/photo.py) | Both at 0, left 20, 30, 40, 50, 55, 60, 65 | Grip and target |
| [Hanoi](../zero_setup/hanoi.py) | Both at 0, right 12, 20, 28, 36, 44 | Stationary disk |

Each view is a 640 × 640 RGB array of unsigned bytes. The controller retains the latest image per view and refreshes the measured state on every call. The adapter excludes external views, object state, contact signals, task counters and rewards from the policy inputs.

## Calibration and priors

The programs apply a half-turn about the measured TCP’s local Z axis before applying the [camera mount transform](../zero_setup/calibration.json). Both camera models use a 60° vertical field of view and principal point (319.5, 319.5) px. Their mount quaternions differ slightly. All tasks assume a known vertical axis and exploit specific colors, shapes or horizontal edges. Each program estimates the scene geometry it needs from RGB and robot motion.

The [template builders](data.md) extract reference geometry, timing and hand commands from the selected demonstrations. The [unmodified replay control](../zero_setup/replay.py), where available, emits the stored targets in order and then holds the final one.

### Mouse

[Mouse](../zero_setup/mouse.py) needs no demonstration. It assumes a purple circular pad, a dark wheel surrounded by a bright panel, and known finger geometry. The initial view checks pad visibility. A two-part wrist motion produces parallax. The policy fits a circle to the projected pad contour and detects the wheel independently. Each estimate needs at least three consistent views and a strict majority of inliers.

The wrist returns home and follows a push line that keeps the wheel within three fingers’ reach. Each step uses the measured wrist and finger angles to track a middle fingertip target. The stroke advances 2.4 mm per step toward the pad center. There is no visual update during the push.

- **Push** keeps the fingertip target halfway between wheel and pad heights. A button can remain depressed while the mouse slides onto the pad.
- **[Click](../zero_setup/click.py)** starts alternating five raised steps and five lowered steps when the remaining stroke falls to 1.3 estimated pad radii. The policy cannot sense button release or confirm a click.

Ambiguous pad detection, insufficient parallax or an implausible reach can end the plan before contact.

### Hammer

[Hammer](../zero_setup/hammer.py) uses demonstration parallax to estimate reference heights for the handle and nail. Online it matches nail head and stem colors in the first frame, estimates height change from a background edge, and finds parallel handle lines during the approach. It blends handle translation and yaw into the grasp, then shifts the path toward the nail. A missed nail detection falls back to the demonstration pixel. If no handle view is usable, the program retains the full reference alignment.

Starting at step 177, the program attempts up to 16 strikes on an expanding spiral. Each uses 30 lift steps and 20 downward steps with measured wrist feedback. The demonstration sets the swing scale. A slipped hammer can leave the wrist tracking accurately while the tool misses.

### Water

[Water](../zero_setup/water.py) · Estimate illumination, triangulate features on the sprayer head and shift the grasp. Fade toward the demonstrated aiming trajectory. No check that water reaches a plant.

### Bucket

[Bucket](../zero_setup/bucket.py) · Align the red food label. Remove horizontal correction from 26 to 75 steps after the estimated grasp, then rely on the demonstrated bucket location.

### Glasses

[Glasses](../zero_setup/glasses.py) · Use the right lens opening to correct position and yaw. Remove the planar correction 85 to 30 steps before the estimated deposit. No subsequent localization of the case or inspection of the hinges.

### Tongs

[Tongs](../zero_setup/tongs.py) · Triangulate the dark pivot beside the red handle. Apply a smooth translation over 18 steps. During approach use translated measured wrist error with gain 1.5, clipping each axis to 40 mm before scaling. Keep demonstrated hand timing. [Retiming](../scripts/tongs_timing.py) is a separate audit.

### Microwave

[Microwave](../zero_setup/microwave.py) estimates a height shift from a bright horizontal edge in the initial left image. The initial right image is unused. At step 55 the program projects the right view and reference image onto horizontal planes, then matches red color edges over yaw angles from −90° to 90° in 2° increments.

The right wrist receives the full planar translation and yaw correction at grasp index 247. These corrections fade to zero by index 309. Both arms retain the height correction. A nonpositive or nonfinite match score ends the plan. A weak positive match can pass, and later food slip or door misalignment receives no correction.

### Assembly

[Assembly](../zero_setup/assembly.py) spends 45 steps on the outward motion and 60 on the return, including settling time. Four views of an edge assumed parallel to the base Y axis give a surface height estimate. The program matches the demonstrated peg and socket contours against local image gradients on a 1 mm grid. Insufficient parallax, inconsistent height or a low score on either side cancels the entire replay.

Replay starts at control step 105. Translation and yaw corrections are independent for each grasp (right replay index 182, left 92). Each fades out between 15 and 65 steps after grasping. A small grasp offset can persist through insertion because the controller has no further visual or force feedback.

### iPad

[iPad](../zero_setup/ipad.py) · Triangulate the bezel. After pickup, fit a six-key grid using pitch inferred from the demonstration. Correct taps with XYZ gains (0.25, 0.20, 0.68). The key order is fixed. No recognition of the displayed code.

### Photo

[Photo](../zero_setup/photo.py) · Add a 210-tick scan, triangulate the black camera grip and red target emblem. Shift the left grasp, then apply 75% of the target displacement to both hands. Shutter timing comes from the demonstration.

### Hanoi

[Hanoi](../zero_setup/hanoi.py) · Use the stationary blue disk to translate the whole bimanual routine. One offset assumes the assembly moves together. There is no search over moves or recovery after a dropped disk.

## Shared alignment

[Shared geometry](../zero_setup/transfer.py) for bucket, glasses and Hanoi estimates the reference work surface from table-edge parallax at demonstration steps 0, 4, 8, 12 and 16. It estimates landmark height from multiple rays. At deployment the edge is assumed horizontally fixed. Its new projection gives a height offset, clipped to ±80 mm. The median landmark displacement is blended in over 16 ticks. Bucket and Hanoi additionally track the translated measured wrist trajectory with gain 0.45 and per-axis error clipped at 30 mm before scaling. The three programs preserve recorded finger angles. In particular, object slip can defeat a nominally correct wrist path.

## Interpreting a hold

When a plan ends, the controller repeats its last absolute command. If it never emitted one, it holds the initial measured posture. `held_from` records the first such step, using zero-based indexing. Both normal completion and early exits can trigger it. Invalid inputs or commands raise errors. Holding a target does not guarantee the robot stops moving or releases contact.
