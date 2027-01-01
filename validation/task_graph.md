# Task graph and physical verification (Phase 5A)

Implemented in src/hrc_studio/task. This is the trusted task state machine,
not the policy and not a motion controller. Nominal H/R eligibility in the
scenario spec is a process assumption. The actual task-executor capability
allowlist is separately supplied, defaults to empty and cannot be replaced
while an attempt is active. Runtime geometry/planning/safety checks must still
reject infeasible actions independently of an eligible nominal capability.

## Interfaces

- assembly_graph() returns A1-A8 TaskSpec records with dependencies, explicit
  process eligibility, exclusive resource and part locks, completion,
  required-before and intermediate physical predicates.
- TaskCoordinator(..., validated_capabilities={(task_id, executor_id), ...})
  accepts only nominal task-executor pairs. A capability requires external
  physical execution evidence; the coordinator does not certify motion.
- candidates(snapshot, held_parts=..., available_agents=...,
  runtime_ineligible={(task_id, executor_id): reason, ...}) returns immutable
  ActionCandidate records including explicit rejection reasons. Held IDs must
  include all controller-owned and kinematically attached parts.
- dispatch(...) atomically rechecks prerequisites, capability, executor
  availability, part safe rest, ownership and all resource reservations.
  Agent capacity is one executing/recovering attempt at a time.
- mark_execution_done(attempt_id, snapshot) is an explicit trusted controller
  acknowledgement. It never grants task success itself. A8 also requires
  mark_inspection_done; A7 requires sample_intermediate to verify the inserts
  seated while the cover remains staged before completing the cover fit.
- sample(attempt_id, snapshot, held_parts=...) checks every declared physical
  postcondition. The default dwell requires 0.5 simulated seconds of consecutive
  physics ticks. A repeated tick cannot increase dwell; a missing or failed
  sample resets it. All active attempts can be sampled on the same tick.
- fail(attempt_id, snapshot, reason) keeps fixture, part and agent reservations.
  confirm_safe_release(..., held_parts=..., controllers_safe=True) requires
  relevant parts resting unheld with positive support contacts and stable
  velocities before releasing locks and allowing retry. Three-attempt and
  600-second episode limits are defaults. expire(snapshot) handles the deadline.
  Descendants of permanently failed prerequisites cannot be dispatched.
- observations() supplies policy-safe task status/attempt data. events and
  attempts preserve terminal failures and explicit controller events for trusted
  recording.

## Physical predicates

Transforms match named target sites and documented fixture/part body frames in
assets/workcells/assembly_v1.xml. Placement is relative to its reference body,
checked in world coordinates with quaternion shortest-angle error. Pose
tolerance is 10 mm/5 degrees by default, 4-5 mm for small pockets. Each
part must have linear speed <=0.02 m/s, angular speed <=0.1 rad/s,
positive normal-force contacts with all designated supporting bodies,
no excessive penetration (>2 mm), no declared ownership and no touching
gripper/human contact (agent body prefixes panda_, human_, worker_).
The final cover requires support from both blocks. The final inspection
rechecks every constituent part. Object symmetries are not enabled in this
conservative initial verifier. Safe-rest recovery is support-based,
not proof of a collision-free new path; dynamic safety and controller
confirmation remain independent. Unit tests use explicit fixture snapshots
and seeded geometry-only reference configurations. Their manually placed
test bodies are not evidence of completed manipulation.

## Evidence

From project root, using the installed native Python environment:
    .\.venv\Scripts\python.exe -m pytest -q tests/test_task_graph.py

14 tests passed in 1.78 seconds: invalid DAG and missing dependencies;
nominal versus validated eligibility; transactional locks, concurrent
independent assignments and shared-jig conflict; stale snapshot/exogenous
runtime rejection; physical prerequisite rechecks; explicit execution,
inspection and intermediate verification; continuous dwell rejection of
gaps, held parts and missing acknowledgements; failure/retry/expiry and
safe lock release; rigid relative transforms; pose, orientation, speed,
missing support and penetration negatives. Native MuJoCo tests checked
all eight final assembly constituent predicates on an explicitly seeded
reference configuration, and 251 actual consecutive physical samples
through the 0.5-second verification window.

Phase 5A is implemented and tested in isolation. Full Phase 5B integration
requires actuated human/robot execution, concurrency and physical task
success without seeded placement; Phase 5C requires disturbance/recovery
integration. Capability pairs must be justified by those motion tests.
