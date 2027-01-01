# Cooperative human command execution — native validation

## Scope

The `HumanTaskController` emits one requested physics tick at a time; `prepare_tick()` may advance an administrative stage but must not call `backend.step()`, while `finish_tick()` verifies that exactly one authoritative tick elapsed. The same human model can be reused. No task completion is awarded by this controller: the scheduler must check the physical task predicates separately. Cancellation retains active grips and never teleports a part.

Initially enabled recipes (prior to the A4 refinement below): A1 (base placement), A3 (left-block placement). They share the native human workcell and use the existing two-link kinematic human surrogate and idealized solver weld. Arm pose commands retain the prior nominal 20 ms sampled trajectory (typically 10 native ticks per pose); the shared controller checks runtime contact on every 2 ms physics tick. The speed limit is therefore a sampled endpoint-displacement bound, not a continuous velocity guarantee. Collision checking is sampled, not swept-volume-certified or human biomechanical validation. The current standby corridor is fixed; interactions with moving robot arms require separately validated concurrent scheduling and supervision.

## Measurements

A native, shared-clock run from the standard `panda_home` keyframe used the following sequence (nominal timestep: 2 ms), with a single `backend.step()` between `prepare_tick()` and `finish_tick()`. No free-body position assignment was used in the live simulation.

| Operation | End tick | Incremental simulated duration | Physical predicate |
|---|---:|---:|---|
| A1 | 11085 | 22.17 s | PASS, target/support/settling predicates |
| A3 | 19970 | 17.77 s | PASS, target/support/settling predicates |
| A4 (diagnostic, disabled) | 25916 | 11.892 s | FAIL, unexpected human contact while lowering; right block retained |

This original failed A4 route was not included in the enabled task capability. Reaching the insert and cover grasp endpoints was refused by the current fixed shoulder geometry even without collision checks. A6/A7 are therefore unsupported; A8 has no demonstrated human execution recipe. No data from these unsupported operations may be treated as a successful task completion.

Reproduce the enabled subset with:

```powershell
.venv/Scripts/python.exe -m pytest tests/test_human_execution.py -q
```

Initial formal test execution: 3 passed in 114.09 s. Results above apply to sequential native execution only; they do not imply concurrent task completion, ergonomic validity, a calibrated human model, or real-world safety certification.



## 2026-12-19: A4 lower-transit refinement

A native A1→A3→A4 diagnostic reproduced the previous A4 failure at tick 25916 and recorded the actual contact pair `human_forearm_geom` / `right_block_geom` (penetration −1.065398 mm, wrist [0.05199973, −0.18000035, 1.14305864] m, elbow [−0.08496780, −0.49796709, 1.09170643] m). The block remained held and the A4 physical verification failed. This original high-transit path is **not** accepted.

A lower part-centre lift waypoint (1.03 m world height instead of 1.08 m) and transit destination (target +90 mm instead of +140 mm) maintain the A4 transfer away from this self-contact configuration. No collision threshold, limb dimensions, native grasp relpose, or task-target tolerance was changed. Replaying the full integration state captured after the actual A1→A3 run yielded A4 completion at tick 28625; native placements passed for the base and right block, with no remaining grip. The corrected human park wrist was [0.08, −0.59, 1.08] m; elbow [−0.19340829, −0.72448945, 1.25222222] m. Because elbow solutions are continuous relative to their previous pose, both execution orders require native validation before A4 is generally enabled.

Fixed-stance reach remains a structural limitation: nominal grasp distances from the shoulder are 0.7152 m (tab 1), 0.7277 m (tab 2), 0.7911 m (insert 1), 0.8024 m (insert 2), 0.7897 m (cover), all exceeding the 0.67 m nominal arm limit. A5 staged-insert target wrist distances also exceed reach, 0.8204 m and 0.8157 m. A2/A5/A6/A7/A8 remain unsupported by this specific human surrogate. A future versioned scene or articulated torso/stance movement, with independently verified contact geometry and clearance, is needed; extending arm limits or silently changing physical geometry would not be valid.

Final native verification of the lowered transit recipe:

| Sequence | A1 completed tick | First block completed tick | Second block completed tick | Physical predicates |
|---|---:|---:|---:|---|
| A1, A3, A4 | 11085 | A3: 19970 | A4: 28625 | PASS on actual replay/sequence |
| A1, A4, A3 | 11085 | A4: 18830 | A3: 27775 | PASS on actual sequence |

The latter native run additionally recorded sampled stationary-home-robot clearance (every 10 physics ticks), at least 0.25 m in all three tasks (measurement cap). This is a diagnostic rather than an integrated protective-stop/swept-volume assertion. The final human parking wrist remains [0.08, -0.59, 1.08] m in both sequences; observed elbow positions varied with predecessor posture. Therefore the scheduler must inspect actual geometry, not infer clearance from the wrist target alone.

`pytest -q tests/test_human_execution.py` passed three tests in 63.10 s after adding A4 to the original A1/A3 integration test. The additional reach-refusal test passed, and the native right-first sequence passed in `validation/results/human_a1_a4_a3.json`. The integration test now parametrizes both orders. To reproduce the latter independent trace:

```powershell
.venv/Scripts/python.exe validation/verify_human_subset.py --order right-first --output validation/results/human_a1_a4_a3_reproduction.json
```

The currently supported human tasks are A1, A3, A4. These are nominal isolated controller checks with actual contact, not a claim of general concurrent safety or complete assembly.


The final parametrized right-first pytest integration check also passed (1 passed in 52.09 s). This brings the current human test module to 5 individually validated test cases, including the original shared-clock and cancellation checks, both assembly orders, and explicit fixed-stance reach refusal.
