# What the benchmark measures

See also the [tongs timing intervention and glasses phase diagnostics](../results/additional/README.md) for two more checks of what success means.

## The mouse counterexample

The [native task](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco/sim/envs/panda_click_mouse_env.py#L592-L645) checks a position threshold and a left-button displacement threshold. When both hold, the display turns blue. Ten consecutive on-pad steps with the display blue suffice. A button pressed before entry can satisfy this rule. A release is optional.

The source-checkout push policy had **176 native successes in 200 trials**. In 159 of those successes the button was already down on the sample immediately before the first on-pad down sample. In the installed environment the corresponding count was **160 of 173**. That finding motivated two additional read-only diagnostics in [sim.py](../zero_setup/sim.py).

| Event | Condition on samples taken after each command |
|---|---|
| New press on pad | Previous and current samples are on pad. Button changes from up to down. |
| Ordered click | After that new press, observe a release of the same press without leaving the pad. |
| Held on entry | Button was down immediately before the first on-pad down sample. This event can coexist with a later new press. |

These signals refer to simulator thresholds. They do not identify the finger, the operator's intent, or the number of physical clicks. The native environment can terminate before release. All rates below use **all trials** as the denominator. We report what was observed through termination and never extend the native horizon.

### Change one movement

Keep perception and approach fixed. In [lift and tap](../zero_setup/click.py), when remaining travel is at most 1.30 estimated pad radii, alternate five steps targeting 1.5 fingertip radii above the estimated wheel and five at the original push height. Continue advancing. This is repeated tapping without a button sensor. The [six development settings](../results/development.csv) used seeds 97500–97519 after a preliminary pilot. The selected schedule observed 14 ordered clicks there. We fixed the schedule before testing seeds 99500–99599.

| Environment and variant, 100 each | Native | New press | Press and release |
|---|---:|---:|---:|
| Installed · push | 90 | 4 | 0 |
| Installed · lift and tap | 96 | 92 | 44 |
| Source · push | 95 | 7 | 1 |
| Source · lift and tap | 96 | 95 | 42 |

Pairing is by scene seed. Only 2 of 100 pairs had byte-identical first wrist views in each installation. Robot reset poses match across seeds. The two programs run on independently rendered images. This comparison includes variation in rendering.

In the installed run, switching from push to lift and tap turned 8 native failures into successes and 2 successes into failures. Ordered clicks gained 44 and lost 0. In the source repeat, native outcomes gained 3 and lost 2. Ordered clicks gained 41 and lost 0. A large change in movement can be mostly invisible to the native score. Testing one deliberate click would require a separate protocol with a longer observation window and a limit on repeated presses.

## Three other gaps between scores and physical skills

- [Hammer](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco/sim/envs/panda_hammer_nail_env.py#L600-L649) checks simulated nail depth. Qualifying hammer–nail contact with sufficient downward speed increments a scripted depth. This does not validate impact energy, material deformation or accurate head-on strikes.
- [Microwave](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco/sim/envs/panda_bimanual_microwave_cook_env.py#L592-L607) checks food inside, door angle magnitude below 0.01 rad and contact with the start button. Heating, press force and sustained switch activation are outside that criterion.
- [Assembly](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco/sim/envs/panda_bimanual_assembly_env.py#L550-L575) requires 30 consecutive peg–bottom contact steps. In the installed run, 112 of 177 successes completed while holding the final command after 560 planned steps. Only 19 of those first contacted the bottom during that hold. For many others, time in contact was accumulating already. No force regulation, fit quality or retention after release is measured.

## Reviewer and maintainer decisions

| Reviewer question | Maintainer action | Remaining test |
|---|---|---|
| Could hidden object poses enter through flattened state? | Restrict observation keys before reset, validate dimensions and reject unrequested views. [Tests](../tests/test_evaluation.py) include extra state and forbidden camera cases. | Run a separate policy process for untrusted submissions. |
| Does a native success describe the behavior? | Keep the official environment untouched for scoring and report extra events with a paired intervention. | Log post-release motion with a separate termination rule. |
| Can the controller run on physical hardware? | Report jumps between commanded targets. The median episode peak is 338 mm for hammer and 283 mm for mouse. These quantify requested changes. Actual travel can be much smaller. | Add velocity, acceleration, force and collision constraints and repeat the benchmark before hardware testing. |
| Are demonstrations and colors doing hidden work? | Disclose the candidate searches and exact templates. The visuals rely on recognizable color and geometry. | Randomize appearance beyond this benchmark and compare with the same uncorrected demonstrations. |
| Do repeated runs match exactly? | Publish both runtimes with matched seeds, command hashes and all failures. | Test calibrated camera drift, observation delay, noise and dynamics shifts one at a time. |

### Scope of the evidence

There is no per-scene manual measurement. Camera intrinsics, hand–eye calibration, robot geometry, synchronized observations and a known task are supplied. These experiments measure performance under DexJoCo's visual and placement randomization with dynamics randomization disabled. They do not isolate the contribution of each perception component. The code and diagnostics share a process. The input filter addresses accidental leakage. It is not a security sandbox.
