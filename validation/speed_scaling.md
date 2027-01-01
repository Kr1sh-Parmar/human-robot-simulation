# Simulated speed reference limiting (5C partial evidence)

The independent safety monitor already emits a requested speed factor: 1.0
at clear separation, 0.5 inside the frozen slow-distance threshold; zero is
a protective stop. The new trusted motion reference limiting acts on nonzero
factors while leaving native physics, joint limits and protective-stop
cancellation intact. It does not lower or redefine any safety threshold.

## Implementation

- `src/hrc_studio/robot/motion.py`: the arm controller advances fractional
  nominal trajectory time by the requested factor once per authoritative
  physical tick. Position references are sampled on the original quintic
  joint path. Velocity is multiplied by the factor, nominal acceleration
  by its square, plus the factor-transition chain-rule term (clipped to the
  manufacturer joint acceleration bounds for feed-forward). Actual actuator,
  joint-speed, position, tracking and contact checks are unchanged. The real
  endpoint-settling timer does not count slowed path time as settling.
  MotionSample reports physical controller ticks, trajectory progress, and
  speed factor separately. Integer trajectory samples and the default 1.0
  factor preserve the pre-existing path.
- `src/hrc_studio/human/motion.py`: each original articulated interpolation
  sample may be subdivided, proportional to the requested speed factor. The
  next 20 ms sampled elbow/wrist update is bounded by the original synthetic
  endpoint displacement cap times that factor. This is reduced distance per
  update, not a full-distance pose jump followed by a wait. Every 2 ms native
  tick is still observed and collision checks are retained. A factor change
  affects the next command sample; no commands are applied between samples.

Both `set_speed_factor(factor)` methods reject invalid/nonfinite inputs and
zero: scheduler-owned cancel/hold is the protective-stop path, not a zero-time
trajectory. The robot also rejects factor changes during an already prepared
physics tick. Robot wrapper propagation and workspace-mode scheduler
integration are tested separately.

## Native test results

Command:
```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_speed_scaling.py
```

5 passed in 8.39 s on the project native MuJoCo environment. The fixture uses
the physical Panda in `assembly_v1.xml` and the physical human-surrogate scene,
not a mock. A small common collision-checked arm joint goal was executed under
constant and changing factors. Each test asserts no tick advancement during
command preparation, exactly one integrated physics tick per prepared command,
trajectory-reference position/velocity consistency, actual joint limits,
contact-free completion and endpoint tolerances.

| Arm reference schedule | Physical ticks | Simulation seconds | Measured peak absolute joint speed (rad/s) | RMS tracking error (rad) |
|---|---:|---:|---:|---:|
| 1.0 | 345 | 0.690 | 0.435715 | 0.00021436 |
| 0.5 | 690 | 1.380 | 0.217552 | 0.00011219 |
| 1.0 -> 0.5 for ticks 75..174 -> 1.0 | 395 | 0.790 | 0.440040 | 0.00016871 |

For the native surrogate, a short wrist target with full speed used 550 ticks
(55 command updates), half speed used 1100 (110 updates), and changing to half
speed during ticks 17..59 used 570 ticks (57 updates). All runs reached the
target; each actual elbow/wrist command displacement was checked against the
factor-dependent cap, and every 2 ms physics tick occurred.

Legacy targeted regression:
```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_robot_motion.py tests/test_human_motion.py -k "not native_a1"
```
9 passed, 1 deselected in 10.04 s; the lengthy human full placement test was
not rerun by this component test command.

## Boundaries

This is **simulated reference limiting**, not safety-rated SSM, continuous
collision detection, a braking-distance proof, force limiting, or certified
human speed measurement. The physical robot cannot instantaneously follow a
new reference speed because of inertia and servo dynamics, and the human
remains a sampled kinematic surrogate. Transition limitations and actual
feedback are explicit rather than implying certified reduced speed.
Gripper contact/open and other fixed dwell commands retain their physical
timing; only arm trajectory references and human pose displacement are scaled.
The frozen stop threshold and independent cancellation remain authoritative.
A complete multi-agent 5C gate requires the remaining workspace and recovery
validation; the evidence here is specifically for the controllers.

Additional legacy shared-clock regression: tests/test_robot_shared_clock.py -k "not full_shared and not retains_physically": 3 passed, 2 deselected in 2.28 s. The omitted tests exercise longer full grasp tasks, not the component speed fixture.
