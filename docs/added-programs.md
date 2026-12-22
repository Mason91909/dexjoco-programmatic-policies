# How seven additional programs adapt a demonstration

[Paired test results](../results/additional/README.md) · [Native scoring](new-task-criteria.md) · [Original four programs](policies.md)

Each program loads one chosen demonstration, including its unaltered sequence of targets. The [replay control](../zero_setup/replay.py) emits those targets in order and then holds the last one. The adapted policy receives the same robot interface, including sparse wrist views. Neither gets the scene seed, reset parameters, object poses, contact events or rewards. A human writes a program for each known task. Color thresholds, trajectories, landmark choices and timing embody task knowledge.

All indices below start at zero. A tick is 20 ms. The simulator may stop the episode before the generator ends. The adapter records reset views even for replay. Each program estimates metric scale using the robot's measured motion and camera calibration. None requests an external view or a manual workpiece measurement.

## Landmarks, control and limitations

| Program | Demonstration, length | Online wrist views used for correction | How it adapts and what it misses |
|---|---:|---|---|
| [Water](../zero_setup/water.py) | 3, 335 | Reset and 24–45 every 3 steps | Estimate illumination, triangulate features on the sprayer head and shift the grasp. Fade toward the demonstrated aiming trajectory. No check that water reaches a plant. |
| [Tongs](../zero_setup/tongs.py) | 0, 401 | 12–42 every 6 | Triangulate the dark pivot beside the red handle. Apply a smooth translation over 18 steps. During approach use translated measured wrist error with gain 1.5, clipping each axis to 40 mm before scaling. Keep demonstrated hand timing. [Retiming](../scripts/tongs_timing.py) is a separate audit. |
| [Bucket](../zero_setup/bucket.py) | 22, 364 | Reset and 28–43 every 3 | Align the red food label. Remove horizontal correction from 26 to 75 steps after the estimated grasp, then rely on the demonstrated bucket location. |
| [Glasses](../zero_setup/glasses.py) | 12, 340 | Reset and 26–41 every 3 | Use the right lens opening to correct position and yaw. Remove the planar correction 85 to 30 steps before the estimated deposit. No subsequent localization of the case or inspection of the hinges. |
| [iPad](../zero_setup/ipad.py) | 1, 304 | Left 12–36 every 4, right 150–170 every 5 | Triangulate the bezel. After pickup, fit a six-key grid using pitch inferred from the demonstration. Correct taps with XYZ gains (0.25, 0.20, 0.68). The key order is fixed. No recognition of the displayed code. |
| [Photo](../zero_setup/photo.py) | 25, 275 | Left 20, 30, 40, 50, 55, 60, 65 | Add a 210-tick scan, triangulate the black camera grip and red target emblem. Shift the left grasp, then apply 75% of the target displacement to both hands. Shutter timing comes from the demonstration. |
| [Hanoi](../zero_setup/hanoi.py) | 14, 942 | Right 0, 12, 20, 28, 36, 44 | Use the stationary blue disk to translate the whole bimanual routine. One offset assumes the assembly moves together. There is no search over moves or recovery after a dropped disk. |

[Shared geometry](../zero_setup/transfer.py) for bucket, glasses and Hanoi estimates the reference work surface from table-edge parallax at demonstration steps 0, 4, 8, 12 and 16. It estimates landmark height from multiple rays. At deployment the edge is assumed horizontally fixed. Its new projection gives a height offset, clipped to ±80 mm. The median landmark displacement is blended in over 16 ticks. Bucket and Hanoi additionally track the translated measured wrist trajectory with gain 0.45 and per-axis error clipped at 30 mm before scaling. The three programs preserve recorded finger angles. In particular, object slip can defeat a nominally correct wrist path.

When a landmark is missing, the shared routine can still use a height correction. Some other programs end early and hold the last command. A nonempty `held_from` can also reflect completion of a full template.

## What was selected

- The [initial development sweep](../results/additional/development.csv) has 160 **raw replay** trials. For each of bucket, glasses, tongs, photo and Hanoi we screened eight short candidates with wrist footage in the first shards, on seeds 97100–97103. This file describes that sweep only. Additional design choices used development scenes in 97100–97119 and, for some programs, 97200–97219.
- Bucket episode 22 passed 4/4. No glasses or photo candidate passed on the four seeds, so short trajectories were used. Hanoi episode 14 gave the only passing replay in that sweep. Tracking feedback changed the development score on bucket from 14 to 16 of 20, on Hanoi from 6 to 8, and on glasses from 7 to 5. We omitted it for glasses.
- Tongs episode 0 had 0/4 in the initial sweep. With wrist feedback it passed 20/20 versus 17/20 for episode 19 on 97100–97119. We selected episode 0. Water used a median-length example and iPad a short example. Water's landmark detector and the iPad correction were also developed using simulated outcomes.
- The 200 evaluation seeds per task were disjoint from development. The comparison estimates the effect of deploying each **complete program** relative to replay of its own chosen demonstration. Selection may favor a program over a different demonstration that would be better for raw replay. A test of vision alone would have to match scanning, wrist feedback, timing and other changes.
