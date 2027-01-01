# Robot trajectory planning and actuation verification

2026-12-18. Phase 3B motion workstream. Dependencies and independent Panda reference are documented in RUNTIME_FEASIBILITY.md and robot_model.md. These tests verify software on the synthetic assembly cell.

## Algorithm
- JointPlanner copies the current live qpos and mocap pose into independent native scratch data, replaces the seven arm coordinates, and calls mj_forward. Any generated native robot/self contact with penetration exceeding the 1 micrometre tolerance rejects that sample. Non-robot resting contacts are excluded. Intentional robot contacts require named, explicit unordered body-pair exemptions.
- Endpoints and linear joint-space edges are checked at a declared maximum 0.02 rad sampled interval (configurable). If direct fails, the search tests bounded deterministic axis-perturbed midpoints and seeded random alternatives. Both detour segments must individually pass. A blocked endpoint or exhausted search returns an explicit MotionPlanningError. This finite search is incomplete and does not certify continuous clearance between samples.
- Each segment follows a rest-to-rest quintic polynomial. Time is rounded upward to the fixed physics timestep and calculated from the polynomial's derivatives (1.875 maximum normalized speed, 10/sqrt(3) maximum normalized acceleration), rated joint limits and configurable speed/acceleration ratios (both 0.20 default).
- MotionController checks the trajectory again against live geometry immediately before execution, checks rated limits, and calls the single authoritative physics adapter once per tick. Native position actuators retain their feedback law. Nominal mass/bias and velocity feedforward are calculated from the actual MuJoCo model. Native force and command limits remain in force. Default 0.005 rad configurable goal/waypoint headroom helps prevent saturated soft-bound tracking; actual joint limits remain unchanged. The gripper control is preserved. No actual arm positions are overwritten during execution.
- Actual arm position/speed and forbidden contacts are checked each integrated step. Completion requires endpoint tracking and joint speed tolerances, not a timer. Cancellation commands current-pose hold and stops controller stepping; this is not a guaranteed instantaneous brake. A separate safety supervisor and moving-body prediction remain downstream requirements.

## Evidence
Run from the project root:

    .\.venv\Scripts\python.exe -m pytest tests/test_robot_motion.py -q
    .\.venv\Scripts\python.exe validation/verify_robot_motion.py

The result JSON records input waypoints, timed segments, declared sample resolution, sample count, terminal metrics and per-20-tick samples of desired and actual q and qdot. Runtime checks calculate tracking error over every tick.

| Verification | Measured result |
|---|---|
| Native direct route | 539 ticks, 1.078 simulated s; 16 contact samples; completed |
| Direct RMS position error | 0.00028124 rad (target <=0.02 rad) |
| Direct max endpoint joint error | 0.00006635 rad (target <=0.01 rad) |
| Direct max observed joint speed | 0.43532 rad/s |
| Known direct workbench collision with valid endpoints | deterministic two-segment detour; 561 contact samples |
| Native detour execution | 4860 ticks, 9.72 simulated s, completed with no forbidden detected contact |
| Detour RMS position error | 0.00035687 rad |
| Detour max endpoint joint error | 0.000009754 rad |
| Detour max observed joint speed | 0.47155 rad/s |
| Obstacle goal | same target contact-free in regular scene, contacts test_obstacle in obstacle scene and is rejected |
| Bounds, unsafe externally assembled route, no-detour budget and cancellation | explicitly rejected or stopped in tests |
| Native integration checkpoint before/after scratch planning | identical |

## Scope limits
This verifies the demonstrated joint-space paths and servo tracking, not reachability of every pregrasp/grasp/lift/transit/place/release/retreat pose for every task. The IK and grasp workstreams deliver those separately and must publish task-level evidence. Geometry is frozen at its current pose during scratch planning: a carried body must be forecast separately as attached to the gripper while moving; other moving bodies require online monitoring and replanning. Runtime checking is discrete and does not establish real-world human safety, continuous collision guarantees, hardware calibration or certifiable braking. Planned acceleration is bounded analytically; actual acceleration/jerk are not yet independently validated.

