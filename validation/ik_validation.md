# Panda inverse kinematics verification (Phase 3B component)

## Implementation
src/hrc_studio/robot/ik.py provides bounded seeded multistart damped least-squares Cartesian IK using the manufacturer-derived FK/Jacobian chain. Candidate steps use an active set at FER joint bounds, line search and deterministic random restarts. Pose errors are in metres and radians, with principal rotation logarithm and a stable near-180-degree branch. Orientation weight is an optimization scale of 0.18 m/rad (not a physical measurement). The caller controls residual tolerances and frame (flange, hand, TCP).

Goals may be expressed relative to the Panda base or in world coordinates by passing a rigid world-from-base transform. Position-only goals and optional conservative joint margins are supported; a successful result returns an immutable seven-joint tuple. Failed solves return no command. An optional endpoint-feasibility callback rejects candidates and triggers further restarts. It does not guarantee collision-free transitions, physical grasping or dynamic tracking.

## Verification
From project root:

    .\.venv\Scripts\python.exe -m pytest -q tests/test_ik.py

17 passed (rerun following optional margin extension), including:
- 20 reference poses from comparison_poses, independently seeded and solved from home. 20/20 reached within 3 mm and 0.05 rad. Maximum observed position error 2.9434 mm; maximum observed orientation error 0.0488339 rad (~2.80 degrees).
- 30 nominal workcell pose goals with vertical downward TCP, including six flexible pickup sites, four fixed staging/placement sites, and five targets relative to the base shifted to its designated jig. Each target was tested at-site and 0.10 m above-site. All 30 converged under 0.3 mm and 0.005 rad independent geometric tolerances and checked against native MuJoCo FK with scratch data. No trusted runtime state was altered.
- Position-only, flange/hand frame, rotated base, near-pi rotation, deterministic restart/feasibility, impossible far target, bounded iteration, margin-constrained solutions from measured hard-limit seeds and malformed input checks.

The kinematic site sweep assumes nominal site coordinates, vertical downward orientation, and a base seated at its fixture for relative placement sites. These are geometric endpoints and omit the grasp-contact-specific tool offset, body collisions, velocity bounds and path constraints. They do not establish complete R02 flexible task execution. Off-fixture insertion or final assembly geometry must be checked by the actual motion planner and grasp controller. The far-target diagnostic reports a conservative reach lower bound rather than an optimized nearest-position residual. For a bounded search failure, infeasibility is relative to that search budget and optional endpoint predicate.

