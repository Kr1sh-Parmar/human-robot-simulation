# Native A6 retention-tab placement (v2 reachable layout)

Date: 2026-12-20. Fixture-specific verification, not an end-to-end assembly result.

`HumanTaskController` now includes the A6 native transfer recipe. The versioned
`assets/workcells/assembly_human_v2.xml` moves only the two initial tab sources
to the existing handover pad, preserving link lengths, joint limits, motion
sampling, fixtures, task targets, and original v1 baseline. See
`validation/tab_layout.md` for independent layout geometry and support checks.

In the A6 diagnostic test, the six earlier assembly components are pre-seated
at the task graph's reference-relative target positions **only during fixture
initialization**, then allowed to settle over 300 native ticks. The two tabs
start at the v2 source positions, except that the partial retry fixture starts
with tab 1 already seated and physically verified. From the settled fixture
onward all parking, grasp/release, arm motion, transfers, contacts, and settling
use native MuJoCo; no component pose is assigned. A real `RobotParkingController`
moves the robot to its independently verified parked pose at tick 372.

An isolated `TaskCoordinator` retains the actual A6 required-before predicates,
resource locks and completion predicates, but removes the upstream dependency
edges because the previous operations are a fixture rather than awarded task
attempts. The coordinator separately requires 250 consecutive elapsed 2 ms
ticks (251 samples) after the human controller acknowledges execution before
A6 success or lock release. The test also verifies that all earlier assembly
components are still physically seated, human and robot both pass park checks,
no grip remains active, and every native tick was independently authorized by
the safety monitor (including command preflight and poststep checks).

## Results

```
$env:OPENBLAS_NUM_THREADS='1'
.\.venv\Scripts\python.exe -m pytest -q -s tests/test_tab_layout.py tests/test_a6_retention_tabs.py
```

**5 passed in 51.73 s** (Python 3.12.5, MuJoCo 3.3.7, fixed 2 ms native step).

| Diagnostic | A6 start tick | Native execution ticks | Simulated execution | Final tick with separate verification | Grip usage | Min monitored clearance |
|---|---:|---:|---:|---:|---|---|
| v2, both tabs unseated | 372 | 15070 | 30.140 s | 15692 | tab_1, tab_2, then empty | >=0.250 m (measurement cap) |
| v2, tab_1 already physically seated | 372 | 9465 | 18.930 s | 10087 | tab_2 only, then empty | >=0.250 m (measurement cap) |
| v1, both sources unreachable | 300 | 0 | 0 s | 300 | none | not a motion trial |

Both v2 cases retained exclusive reservations during execution and released
only after the measured completion dwell; no protective stop occurred. Both
v2 layout-only checks also passed; these check reset equivalence of the
unmodified geometry/controls and verify source support, positive native normal
forces, unchanged assembly parts, and collision-checked reach. The v1 negative
case fails before issuing any movement or activating a weld, with unchanged
qpos, mocap position and tick.

The retry test is a fixture diagnostic, not a demonstration of a full
interrupted execution/recovery episode. The human surrogate uses idealized
kinematic grips (solver welds), with sampled collision-checked trajectories;
this evidence does not establish continuous collision safety, ergonomic
validity, safe overlapping robot/human execution, or regulatory compliance.
The complete integrated A1-A8 episode is a separate acceptance gate.
