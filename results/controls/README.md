# Matched controls and behavior checks

[All policy episodes](../episodes.csv) · [Scores](../scorecard.csv) · [Native rules](../../docs/review.md) · [Run the suite](../../docs/reproduction.md)

Where a raw demonstration is available for replay, we compare the controller and the unmodified commands on matched seeds. Other checks ask whether a native pass captures the intended movement. These controls do not add episodes to the main success rate.

## Does the complete program improve on replay?

For each task, both arms of the comparison use the same demonstration and the same 200 scene seeds. Replay sends the original absolute commands, then holds the last one. The program may also change timing, add an active scan or use measured wrist feedback. The [scorecard](../scorecard.csv) leaves missing replay fields blank.

| Task | Replay A / B | Program A / B | Replay | Program | Change, percentage points | Gains / losses |
|---|---:|---:|---:|---:|---:|---:|
| Tongs | 4 / 5 | 100 / 100 | 4.5% | 100.0% | +95.5 | 191 / 0 |
| Water | 32 / 33 | 95 / 95 | 32.5% | 95.0% | +62.5 | 126 / 1 |
| Bucket | 84 / 76 | 83 / 81 | 80.0% | 82.0% | +2.0 | 19 / 15 |
| Photo | 6 / 4 | 72 / 74 | 5.0% | 73.0% | +68.0 | 142 / 6 |
| iPad | 6 / 2 | 72 / 70 | 4.0% | 71.0% | +67.0 | 134 / 0 |
| Hanoi | 15 / 6 | 50 / 47 | 10.5% | 48.5% | +38.0 | 86 / 10 |
| Glasses | 25 / 16 | 28 / 19 | 20.5% | 23.5% | +3.0 | 26 / 20 |

A and B are success counts out of 100 on seeds 99000–99099 and 99300–99399. A gain is a failure under replay and a success under the program, a loss is the reverse. Unadjusted two-sided exact binomial tests on discordant pairs give p = 0.608 for bucket, p = 0.461 for glasses and p < 0.001 for each of the other five. These exploratory comparisons concern the chosen templates under this simulator. The two small gains are inconclusive. In particular, high bucket success alone is weak evidence for useful adaptation.

**Matching.** All 1,400 pairs matched on seed and initial robot state. Only 181 pairs had an identical first RGB hash (left wrist for dual-arm tasks). Separate renders can differ, and robot hashes alone cannot verify the entire scene. Replay ignores images. All 2,800 trial records are included, with zero numerical or timing failures. A missing visual feature can end a generator early. A nonempty hold field also occurs on ordinary template exhaustion.

The programs succeeded in **986/1,400** matched scenes (70.4%) and the corresponding replays in **314/1,400** (22.4%). The 48.0 percentage point difference concerns complete programs, including scanning, timing, transfer and feedback. It cannot be attributed to vision alone. The [pair file](pairs.csv) records both outcomes per seed, the initial robot digest, view agreement, stability flags and command hashes.

## Press and release

The [native task](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco/sim/envs/panda_click_mouse_env.py#L592-L645) checks a position threshold and a left-button displacement threshold. When both hold, the display turns blue. Ten consecutive on-pad steps with the display blue suffice. A button pressed before entry can satisfy this rule. A release is optional.

The source-checkout push policy had **176 native successes in 200 trials**. In 159 of those successes the button was already down on the sample immediately before the first on-pad down sample. In the installed environment the corresponding count was **160 of 173**. That finding motivated two additional read-only diagnostics in [sim.py](../../zero_setup/sim.py).

| Event | Condition on samples taken after each command |
|---|---|
| New press on pad | Previous and current samples are on pad. Button changes from up to down. |
| Ordered click | After that new press, observe a release of the same press without leaving the pad. |
| Held on entry | Button was down immediately before the first on-pad down sample. This event can coexist with a later new press. |

These signals refer to simulator thresholds. They do not identify the finger, the operator's intent, or the number of physical clicks. The native environment can terminate before release. All rates below use **all trials** as the denominator. We report what was observed through termination and never extend the native horizon.

### Finger timing

Keep perception and approach fixed. In [lift and tap](../../zero_setup/click.py), when remaining travel is at most 1.30 estimated pad radii, alternate five steps targeting 1.5 fingertip radii above the estimated wheel and five at the original push height. Continue advancing. This is repeated tapping without a button sensor. The [six development settings](../development.csv) used seeds 97500–97519 after a preliminary pilot. The selected schedule observed 14 ordered clicks there. We fixed the schedule before testing seeds 99500–99599.

| Environment and variant, 100 each | Native | New press | Press and release |
|---|---:|---:|---:|
| Installed · push | 90 | 4 | 0 |
| Installed · lift and tap | 96 | 92 | 44 |
| Source · push | 95 | 7 | 1 |
| Source · lift and tap | 96 | 95 | 42 |

Pairing is by scene seed. Only 2 of 100 pairs had byte-identical first wrist views in each installation. Robot reset poses match across seeds. The two programs run on independently rendered images. This comparison includes variation in rendering.

In the installed run, switching from push to lift and tap turned 8 native failures into successes and 2 successes into failures. Ordered clicks gained 44 and lost 0. In the source repeat, native outcomes gained 3 and lost 2. Ordered clicks gained 41 and lost 0. A large change in movement can be mostly invisible to the native score. Testing one deliberate click would require a separate protocol with a longer observation window and a limit on repeated presses.

## Why 100% on tongs deserves a second look

The native counter remembers closures before lifting. It can also end the episode before the final reopening. We separately required native success **and** three complete open → close → reopen cycles in the last uninterrupted interval at least 10 cm above the table, observed by native termination. Open is ≥ 0.10 rad, closed is ≤ −0.07 rad. A reopening can start the next cycle.

| Cohort, independent of the main test | Native | Three complete cycles while lifted |
|---|---:|---:|
| [Initial check](tongs-audit.csv), 99700–99729 | 30/30 | 0/30 |
| [Matched follow-up](tongs-timing.csv), original, 99800–99829 | 30/30 | 0/30 |
| Same follow-up, retimed fingers | 29/30 | **28/30** |

In the initial audit, every rollout showed one complete cycle while lifted. The first arming event occurred below the threshold. We cannot infer what would happen after termination. The [intervention](../../scripts/tongs_timing.py) preserves wrist targets in the template, softens the grasp from tick 95 and schedules three 40-tick cycles from tick 210. It uses finger poses from demonstration ticks 95, 210 and 240. Six blends were explored on 97100 and the selected one checked on 97101–97109. In the follow-up, all initial robot states and the first 95 commands matched within pairs. Wrist image sequence hashes differed in every pair. These results are separate from the 200 primary trials.

## Where glasses fail

In a [separate 40-episode audit](glasses-audit.csv) on 99700–99739, the reconstructed native counter and termination agreed throughout 37,140 control steps. Both hinges exceeded 1.1 rad together in 23 scenes. The reference point entered the case bounds in 20. Only 13 met both requirements at the same instant and 12 held them for the required 50 consecutive ticks.

| Mutually exclusive outcome | Trials |
|---|---:|
| Neither event | 11 |
| Fold only | 9 |
| Inside only | 6 |
| Both at different times only | 1 |
| Simultaneous for fewer than 50 ticks | 1 |
| Native success | 12 |

This points to achieving the joint condition as the larger problem in this sample. The criterion uses an axis-aligned box around a reference point and does not require release. A useful next test would recheck hinge state and locate the case after pickup.

## Reproduce these checks

After [installation](../../docs/reproduction.md), run the following commands from the repository root. The first reuses completed policy trials. The audit scripts write their own CSV files under `runs/`.

```bash
export MUJOCO_GL=egl
WORKERS=2 bash scripts/reproduce.sh --controls
python -m scripts.audit_glasses
python -m scripts.audit_tongs
python -m scripts.tongs_timing
```

The [matched records](pairs.csv) and [build manifest](builds.json) can be checked without simulation using `python -m zero_setup.paired`. See [trial provenance](../README.md) for the downloadable logs. [Template selection](development.csv) and [tap development](../development.csv) are excluded from the evaluation.
