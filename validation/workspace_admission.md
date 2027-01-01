# Shared workcell workspace admission

Development checkpoint (phase 5B/5C, 2026-12-19); tested component, not a completed physical assembly or certified safety gate.

The existing task coordinator reserved the parts and fixtures separately, so A1-human and A2-robot could run at once despite conflicting arm trajectories. Previously retained native evidence therefore matters: the parallel seed 42 run reached the 0.10 m protective stop after 9.680 s of simultaneous movement; the sequential run reached the same stop after the robot completed A2 but remained near the human task's path. Simple mutual exclusion alone does not prove a stationary robot's configuration is safe.

`WorkspaceAdmissionPlanner` in `src/hrc_studio/task/workspace.py` adds a trusted, conservative *admission* constraint, independent of policy scores and graph/fixture feasibility:

1. Only one active executor in the whole shared assembly volume, including verification and retained failed custody/recovery. A separate parking controller also exclusively reserves admission. There is no generally allowed concurrent task pair currently.
2. Human dispatch requires current verified robot parking, and robot dispatch requires current verified human parking. These flags must be recomputed from native geometry/controller state, not from previous task status or a completed parking command alone. An idle robot's pose checker and motion controller are separate in `robot/parking.py`.
3. `is_human_parked(backend)` recognizes wrist positions within 5 mm of native initial (0.08, -0.59, 0.68) m or folded idle (0.08, -0.59, 1.08) m. It verifies the three controlled arm collision geometries are associated with the proper mocap bodies and have native transforms consistent with current commands. The complete positive-Y projection of each capsule/sphere must stay at or behind y=-0.44 m (the front edge of this worktop), and no human grasp weld may be active. A wrist alone cannot certify that the elbow is retracted. This proof is specific to `assembly_human_v1` and rejects missing geometry/equality definitions.
4. The scheduler must pass the returned `runtime_ineligible` mapping to both `TaskCoordinator.candidates` and `TaskCoordinator.dispatch`, recomputing it at every decision and immediately after each dispatch. The ledger preserves its earlier dependency, resource, physical readiness and capability rejections. A safety stop remains independently enforced by `SafetySupervisor` using the unchanged 0.10 m stop / 0.12 m resume thresholds; no threshold is relaxed here.

The planner authorizes entry based on a trusted current snapshot and current idle proof; it never advances time or modifies either actor's position, and it does not use hidden worker state or expose true native poses to the decision policy. The map is deterministic; human/robot idle facts alone cannot establish safe future trajectories. Every moving controller still needs native contact/path checks and the tick-level protective supervisor. The sampled geometry and idealized kinematic human are not certified swept-volume or industrial safety guarantees. Mixed concurrent operations are deliberately withheld pending separate route-pair validation. The old explicitly experimental configurations remain available for reproducing failed experiments; the guarded configuration must opt into this admission layer.

## Verification

```
.venv/Scripts/python.exe -m pytest -q tests/test_workspace_admission.py
# 4 passed in 1.61 s
.venv/Scripts/python.exe -m pytest -q tests/test_workspace_admission.py tests/test_task_graph.py tests/test_safety_supervisor.py
# 29 passed in 2.32 s
```

The tests prove deterministic denial of both park directions, preservation of earlier rejection reasons, reservation by parking and active/recovering tasks, and atomic denial of A2 robot dispatch while A1 human owns the otherwise disjoint shared volume. The latter uses the real MuJoCo workcell snapshot after 300 settling ticks (no fabricated placement/claim of completed operation). Native geometry verifies initial human park, a folded park, and rejection of: the identical wrist target with elbow projecting toward the worktop; a command not yet represented in native transforms; and an active grasp weld. Folded geometry manipulation in this unit test is an explicit test fixture, not task execution evidence. Actual shared-controller task/parking route tests are recorded separately.

Native initial reset and the same backend after 300 settling ticks both satisfy the human park proof. The independently measured end-of-A1 wrist (0.08, -0.59, 1.08) with elbow (-0.222715, -0.555312, 1.252222), and end-of-A3 wrist (0.08, -0.59, 1.08) with elbow (-0.216989, -0.658094, 1.252222), also meet the front-plane requirement (even positive-Y arm capsule extent is less than -0.44 m).
