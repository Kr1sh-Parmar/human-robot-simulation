# Extended Panda task capability validation (development 2026-12-19)

Native actuator/contact-only manipulation. No scene asset, gripper stiffness, physics threshold, task graph predicate or task pose is changed. In A3/A4 fixture tests the base is pre-seated **before** the first integration step; this is a test prerequisite, not credited A1 execution. Human geometry is stationary in all robot-specific validation. Collaboration-level clearance and scheduling remain separate gates.

## Named profiles and model controls

`robot/manipulation.py::robot_task_spec` maps A2 cover (original profile), A3 left block and A4 right block to explicit named sites, supports and parts. The block grasp TCP is 10 mm above the authored block centre, avoiding guide contact with a downward, yaw-zero grip. A bounded nonzero `grasp_tcp_z_offset_m` offsets the planned source and destination TCP consistently, never body state. Unmapped tasks fail closed. `set_speed_factor(factor)` propagates the trusted nonzero speed factor to current/new arm trajectories; gripper close/release dwell remains nominal and timeout measured in simulated time. Protective factor zero requires scheduler cancellation instead of reference scaling.

`robot/execution.py::robot_task_controller` extends the task-level factory to A5. A5 stages both inserts in order, each transfer using yaw zero and 12 mm TCP offset; it retains child custody on cancellation and fails if cover or staged prefix is invalid. A retry may reuse a physically verified existing staging pose, recording no new transfer. A5 reports completed only once all three graph predicates (cover + both inserts) pass. The scheduler must still reserve both parts and independently satisfy its normal postcondition dwell before crediting the task.

## Actual native measured trials

Initial pre-seated base fixture, then A3 seed11 and A4 seed42 in one continuous scene, 2 ms integration, real collision geometry and safety observation at every shared tick:

| task | completion tick | max lift (mm) | error (mm) | angular error (rad) | stable ticks | min robot-human separation (m) |
|---|---:|---:|---:|---:|---:|---:|
| A3 | 7576 | 89.841 | 0.136 | 0.0000831 | 250 | >=0.25 |
| A4 | 15078 | 89.073 | 0.252 | 0.0001476 | 250 | 0.238036 |

Both independent graph postconditions and previously placed parts remained valid. `python -m pytest tests/test_robot_block_capabilities.py -q -s`: 2 passed in 51.37 s before additional profile validation assertions, all native.

A2→A5 sequence from reset, seed42, no pre-placed cover or inserts. Full real A2 cover placement; then actual sequential insert transfers through shared clock with per-tick safety checks. Safety measurement cap .25 m; all readings >=.25 m. The original sequence probe result is stored in `validation/results/robot_a5_sequence_probe_seed42.json`.

| constituent | completion tick | max lift (mm) | error (mm) | angular error (rad) | stable ticks |
|---|---:|---:|---:|---:|---:|
| A2 cover | 9528 | 79.106 | 0.516 | 0.0005719 | 250 |
| A5 insert1 | 16914 | 85.876 | 0.243 | 0.0014309 | 250 |
| A5 insert2 | 24508 | 85.444 | 0.397 | 0.0013196 | 250 |

The exact sequence was reproduced by the composite factory, including all A5 physical graph predicates and no credit during first-constituent completion. `python -m pytest tests/test_robot_insert_staging.py -q -s`: 3 passed in 75.62 s. Other cases verify missing prerequisite refusal without stepping, already-staged reuse with zero new transfer credit, and actual partial-grasp cancellation retaining insert1 custody. No empirical reliability inference from single deterministic trials.

## Exploratory negative cases retained

- A3 yaw +pi/2, +10 mm TCP: collides with neighbouring right block on descend. Yaw 0 selected from physical evidence, not hidden-state policy access.
- A5 insert1 yaw 0, +1 mm TCP: tray/finger collision on descend. +9 mm: tray/finger contact during close. +11 mm: cover/finger collision on lower. +14 mm: bilateral physical grasp lost during transport. Yaw +pi/2 +12 mm: neighbouring insert collision. Both +12 mm yaw-zero transfers independently succeed from pre-staged cover fixture and then succeed in actual A2→A5 sequence. The narrow height window is a limitation; arbitrary perturbation robustness has not been established.
- A1 remains disabled; previous unsuccessful contact probes are documented in `validation/robot_shared_clock.md`.

## A7 exploratory constituent profiles (not enabled)

A7 not included in the robot task factory. Three constituent probes succeeded independently against **pre-seated initial prerequisites**, stationary human and seed11. Direct native manipulator changes are backward-compatible defaults: `opening_command` enables physically narrower jaw opening through the same actuator (no geometry/force edit); `destination_contact_supports` separates destination site owner/frame from one or more required contact supports. All declared multi-support contact bodies must exhibit positive native normal force throughout stable dwell. Default profiles retain original single contact support and jaw command 255.

| profile | settings | result |
|---|---|---|
| A7 insert1 | yaw pi/2, +12mm TCP, open command 160 | completed at 7400 ticks, 88.660mm lift, .035mm error, 250 stable ticks |
| A7 insert2 | yaw pi/2, +12mm TCP, open command 130 | completed at 7400 ticks, 88.672mm lift, .056mm error, 250 stable ticks |
| A7 cover final | original downward cover grasp, target site attached to base, supports left_block/right_block | completed at 7401 ticks, 128.800mm lift, .365mm error, 250 stable ticks, full graph physical postcondition passed |

Fully open jaw A7 insert1 fails on cover (yaw 0) or other insert (yaw pi/2). Insert2 open-command 160 fails on already installed insert1 during opening; 130 clears it in the nominal fixture. These geometry dependencies and narrow tolerances require robustness tests, not arbitrary acceptance.

`validation/verify_robot_a7_probe.py` exercises a continuous real three-constituent sequence from pre-seated A7 initial prerequisites; it attempts a 251-tick continuous physical intermediate check before starting cover installation. This is diagnostic and **not** the integrated coordinator's intermediate acknowledgement. Production A7 requires a composite controller with exact shared-clock handshake with `TaskCoordinator.sample_intermediate`, safe hold and bounded timeout while waiting for verified dwell, and actual A6-to-A7 full episode validation. Failed partial A7 attempts may require explicit rework/recovery because its original DAG preconditions require staged inserts before dispatch; this is unresolved. No A7 global capability or full-assembly claim is made.

Continuous A7 diagnostic result (seed11, pre-seated prerequisites): PASS. Insert1 tick7400 (0.035mm error, 88.660mm lift), insert2 tick14500 (0.044mm error, 88.671mm lift), independent 251 sampled ticks of intermediate physical validity, cover final tick22028 (0.351mm error, 128.643mm lift), all three component graph postconditions passed. The final full-assembly graph check passed. Result: `validation/results/robot_a7_sequence_probe_seed11.json`. This proves the constituent continuous physics sequence only; no task-level A7 factory/acknowledgement integration or complete workflow claimed. Final quick profile/prerequisite tests: 3 passed in 1.37s after opening/multi-support additions.

## 2026-12-20 — A7 composite controller / real coordinator verification

The earlier diagnostic now has an integrated controller, `FinalAssemblyController`, enabled through the experimental full-workflow configuration. The controller installs both inserts, waits in a native actuator hold, and prohibits cover start until the trusted scheduler reports a successful continuous physical verification window through `TaskCoordinator.sample_intermediate`. The independent coordinator's attempt ID, current native snapshot, 500 ms dwell, task and executor are checked before the acknowledgement is accepted. Final completion still requires coordinator verification; no assignment by the controller is treated as assembly credit.

Dedicated native verification command: `OPENBLAS_NUM_THREADS=1; python -m pytest -q -s tests/test_robot_final_assembly.py` (project `.venv`, on Windows PowerShell the environment variable is set with `$env:OPENBLAS_NUM_THREADS = '1'`). Result: **3 passed in 72.28 s**, seed 11 for the full diagnostic. This fixture initially seats known A7 prerequisites; it is not evidence that A1–A6 executed in the same episode. Subsequent insert/cover manipulation and all dwell ticks are real MuJoCo physics.

| Evidence | Observed |
|---|---:|
| Insert 1 completion tick / placement error | 7,400 / 0.03521 mm |
| Insert 2 completion tick / placement error | 14,500 / 0.04432 mm |
| Intermediate gate samples / acknowledgement tick | 251 / 14,750 |
| Cover completion tick / placement error | 22,027 / 0.35150 mm |
| Final coordinator success tick | 22,277 |
| Cover maximum lift | 128.643 mm |
| Minimum monitored separation | ≥ 0.25 m (monitor cap) |
| Terminal live custody / locks retained after success | none / none |

Negative tests: missing initial prerequisites are refused without advancing the physics clock; incomplete and wrong-attempt intermediate results cannot authorize the cover; cancellation with a physically held insert retains insert custody. The isolated suite validates the native scheduler acknowledgement and complete three-transfer A7 operation at its nominal fixture. Full A1–A8 execution, broader perturbations and partial-A7 rework remain independent acceptance requirements. No safety limit was changed.
