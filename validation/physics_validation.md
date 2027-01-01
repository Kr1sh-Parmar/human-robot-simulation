# Phase 2B — Independent rigid-body validation

2026-12-18. Measured evidence for P02–P06 in [acceptance.md](acceptance.md).

## Method

Actual MuJoCo 3.3.7 was run from the project Windows Python 3.12.5 virtual environment. Tests use independent minimalist MJCF fixtures (not the workcell or physics-adapter implementation) so known analytic mechanics provide separate oracles. For all three timestep values 2, 1 and 0.5 ms, use semiimplicit Euler, Newton solver 100 iterations, solver tolerance 1e-12, elliptic friction cone, gravity 9.81 m/s² and 0.1 kg test bodies. The production workcell must independently pass scene-specific stability and contact checks. This report establishes the controlled reference tests and nominal timestep acceptance; it does not imply calibrated contact/material or robot safety fidelity.

Reproduction from the project folder:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_physics_validation.py -q
.\.venv\Scripts\python.exe tests\test_physics_validation.py
```

Actual result: **12 passed in 0.91 s**. Full measurements: [results/physics_validation.json](results/physics_validation.json). The tests are deterministic fixtures with no stochastic draw.

## P02 — Free fall

Sphere starts at 1 m, radius 0.05 m, rest. Sample at 0.25 s, before contact. Reference displacement = 0.5 × 9.81 × 0.25² = 0.3065625 m; speed = 9.81 × 0.25 = 2.4525 m/s. Both errors must be <=2%.

| dt (ms) | Displacement (m) | Displacement error | Speed (m/s) | Contacts |
|---|---:|---:|---:|---:|
| 2 | 0.309015 | 0.800% | 2.452500 | 0 |
| 1 | 0.30778875 | 0.400% | 2.452500 | 0 |
| 0.5 | 0.307175625 | 0.200% | 2.452500 | 0 |

All speed errors below 6e-15 relative. Pass at all timesteps. Semiimplicit Euler's expected first-order displacement error halves when dt halves. No contact oracle contamination.

## P03 — Friction and sliding

The 0.1 kg block has x/z prismatic motion and fixed orientation to explicitly isolate translational Coulomb sliding. It settles for one second, then starts at 1 m/s with no x damping or applied x force. Both surfaces have friction coefficient 0.30. Fit least-squares velocity slope from t=0.04–0.25 s to exclude initial contact transient and stop. Reference deceleration = mu × g = 2.943 m/s², stopping distance = 1/(2 × 2.943) = 0.169895 m. Threshold: slope relative error <=5%; independent supplementary RMS pre-stop velocity error <=0.03 m/s.

| dt (ms) | Fitted deceleration (m/s²) | Relative error | Velocity RMS error (m/s) | Final travel (m) |
|---|---:|---:|---:|---:|
| 2 | 2.942168 | 0.0283% | 0.010642 | 0.168990 |
| 1 | 2.937490 | 0.1872% | 0.007383 | 0.169495 |
| 0.5 | 2.945996 | 0.1018% | 0.002572 | 0.169758 |

Final speed magnitudes <1.4e-14 m/s. Pass at all dt. Fitted slope need not improve monotonically with dt under compliant contact; the pre-stop velocity RMS and travel error reduce and fitted slopes remain inside tolerance. The fixture excludes block rotation/toppling and material calibration, so does not prove friction coefficient in an actual gripper.

## P04 — Stable support, reaction and settling

Free 0.1 kg box half-height 0.05 m starts at z=0.30 m. Sample every tick in the last half-second of a five-second simulation. Expected terminal center height 0.05 m, support force mass × gravity = 0.981 N. Acceptance from protocol: height error <=2 mm, speed <=0.02 m/s, angular <=0.1 rad/s, persistent penetration <=2 mm. Supplementary support force relative tolerance 5%.

| dt (ms) | Mean height (m) | Peak penetration (mm) | Max speed (m/s) | Mean support force (N) | Minimum contacts |
|---|---:|---:|---:|---:|---:|
| 2 | 0.04989224 | 0.1078 | 8.885e-16 | 0.981000 | 4 |
| 1 | 0.04989224 | 0.1078 | 1.729e-15 | 0.981000 | 4 |
| 0.5 | 0.04989224 | 0.1078 | 3.427e-15 | 0.981000 | 4 |

Zero angular speed in this symmetric fixture, no nonfinite state. Small steady penetration follows compliant contact, below the physical acceptance limit. All gates pass.

## P05 — Timestep convergence

2 ms, 1 ms and 0.5 ms all pass P02–P04. Halving timestep halves free-fall displacement error. Deceleration spread across the tested set is approximately 0.008506 m/s² (0.289% of reference), less than 5%; settled height difference under 2e-16 m. Pre-stop velocity RMS error falls from 0.01064 to 0.00257 m/s. Therefore 2 ms is acceptable **for these fixtures**. Full workcell, actuated robot and grasp/contact convergence must be reevaluated with their final geometry, control and solver settings.

## P06 — Physical collision / support withdrawal (partial gate)

- A sphere with x-only translation moves at 1 m/s toward a wall; the sphere–wall contact pair is emitted by actual engine collision detection. Peak center x=0.18174 m, within predefined test <0.19 m (ideal first contact x=0.175 m). Peak speed 1 m/s with no nonfinite state.
- Sphere initially rests on a declared kinematic support at z=0.36963 m; support reaction 0.981 N. Withdraw support continuously 0.8 m over 0.30 s using mocap position. The free sphere falls from its starting height and reaches floor contact at z=0.04963 m. No object pose override or teleport occurs. This proves physical drop and support removal in the minimal scene.

P06 manipulation-specific failure declaration and recovery are intentionally pending Phase 3C. The controlled obstacle/support physics portions pass. The test suite does not claim detection of failed gripper actions before the physical gripper, task verifier and recovery contracts are built.
