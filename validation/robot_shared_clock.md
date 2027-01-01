# Robot shared-clock validation (development batch, 2026-12-19)

Implemented in `src/hrc_studio/robot/motion.py` and `src/hrc_studio/robot/manipulation.py`.

## Shared kernel contract

- For every running actor, call `prepare_tick()` to write its native commands without advancing time. If preparation succeeds, advance the shared `MujocoBackend` **exactly once**, then call `finish_tick()` to consume actual measured outcomes. Scheduler owns the clock; controller `.step()` preserves standalone use by composing those three operations. Controller `False` return requests no tick; `status` explains failure or terminal state.
- Duplicate preparation or finish without preparation raises, and a missing/extra backend tick fails closed and commands hold. Cancel clears a prepared request and preserves any gripper custody. No live object pose, mass, external force, equality or velocity assignment was introduced by robot changes.
- `held_parts` is conservative custody, not successful placement proof. It latches an object when closing causes partial/complete contact, clears after the existing release force predicate is verified, and retains custody through stop/failure (including potential drops requiring independent recovery checks).

## Measured checks

Using the project `.venv`, seed 11 and `assembly_human_v1.xml` with a stationary human collision geometry, a real native A2 cover transfer succeeds at tick 9258 (18.516 simulated seconds), 0.078687679 m maximum lift, 0.000428342 m placement error, 0.000277926 rad angle error and 250 stable ticks. This is a nominal deterministic physical profile, not multi-agent motion or empirical reliability evidence.

`python -m pytest tests/test_robot_shared_clock.py -q`: **5 passed** in 69.01 s after custody implementation. Tests verify exact state parity of standalone/shared scheduling for 30 motion ticks and 15 manipulation ticks, single-tick invariant, fail-closed clock misuse, cancellation, full native cover completion + custody lifecycle on human-geometry scene, and actual bilateral-grasp cancellation retaining custody. Previous `python -m pytest tests/test_robot_motion.py tests/test_manipulation.py -q`: **11 passed**, 80.54 s, before custody-only addition. No mocked physics was used.

## Exploratory A1 capability probes (not enabled)

A1 uses the same `PickPlaceController` and named base geometry/supports/sites, seed 11, human scene, nominal profile with differing yaw and temporary diagnostic TCP vertical offsets. The offsets were applied only to controller targets in a diagnostic script, not to geometry, physics state or production API. All exploratory failures retained; no relaxed safety, no new task approval.

| yaw (rad) | TCP delta z (m) | terminal stage | tick | observed reason |
|---:|---:|---|---:|---|
| 0 | 0 | descend | 1500 | finger/base collision |
| +π/2 | 0 | lift | 3117 | lost bilateral grasp |
| -π/2 | 0 | lift | 3634 | lost bilateral grasp |
| π | 0 | descend | 2281 | finger/base collision |
| 0 | .005 | lift | 3099 | lost bilateral grasp |
| +π/2 | .004 | lift | 3104 | lost bilateral grasp |
| 0 | .008 | lift | 3079 | lost bilateral grasp |
| +π/2 | -.004 | descend | 1500 | finger/base collision |

All failed lift cases attained <0.14 mm maximum lift, nowhere near the 60 mm measured lift criterion. The robot A1 capability remains disabled; shape/handle grip design and contact trajectory need separate engineering before bounded repeatability testing. A2 remains the only physically verified robot task profile in these checks. Concurrent human and robot movement still needs scheduler-level validation rather than inferring it from stationary-human geometry.
