# Reference scenario — collaborative modular assembly

Version: scenario design 0.1, 2026-12-18. See PLAN.md and validation/acceptance.md. This document fixes the first development scenario and its semantics; coordinates are initial design values pending actual asset import, inverse kinematics (IK), geometry and path tests. It does not certify reachability or physical safety.

## Purpose

One human and one Panda-class collaborative arm assemble a reusable modular kit in a common workcell. Separate material staging, base assembly and cover preparation give independent tasks that can overlap, then shared fixtures create real resource contention. Flexible tasks permit independent executor and authority choices. The primary experiment studies decision-making uncertainty and recovery; visual detail serves interpretation. The nominal cell is synthetic, in SI units, and is not a calibrated replica of an existing factory.

## Physical scene

Coordinate frame: right-handed world, z upward, x across table from robot to human, y away from worker. Gravity (0,0,-9.81) m/s². Worktop is horizontal; provide visible floor, workbench, clearly differentiated parts/fixtures and a neutral lighting preset. Floor contact, object contacts and both agents' collision geometries must be represented by physics; render meshes may simplify collision meshes. Table positions below refer to object centers unless noted. Scene dimensions must be configurable.

| Element | Nominal geometry/pose (m) | Notes |
|---|---|---|
| Worktop | x [-0.72,0.72], y [-0.44,0.44], top z=0.90 | thickness 0.06; floor and table fixed |
| Robot mount | (-0.48,0.18,0.90), vertical base | nominal Panda, mounted according to model frame, gripper swept volume included |
| Human stance | feet center (0.32,-0.65,0) | faces +y; standing body around 1.65–1.80 m configurable; feet outside tabletop |
| Shared base jig | (0.00,-0.18,0.91) | nominal kit footprint 0.20 × 0.15; fixture footprint 0.25 × 0.21; passive guides, no invisible holding |
| Cover staging jig | (0.02,0.05,0.91) | footprint 0.22 × 0.20; independent of base jig |
| Base and cover source pads | (-0.24,-0.18,0.91) and (-0.24,0.03,0.91) | separate open pickup poses, no source stacking |
| Shared part tray | (0.255,0.00,0.905) | initial pocket grid, x=0.20/0.26 and y=-0.09/0.00/0.09; confirm swept gripper clearance and increase pitch or use separate pads if needed |
| Handover pad | (0.23,-0.30,0.91) | optional location for staged release-and-pickup; only enable after both-agent reach tests |
| Optional obstacle | variant pose/size declared by scenario | visible physical geometry, never spawn inside an occupied volume |

The nominal robot reach of 0.855 m is an envelope, not an IK guarantee; gripper approach, posture and joint limits define the actual reachable set. Source: Franka Emika FER data, as detailed in docs/provenance.md. Human upper-arm and forearm-plus-hand lengths initially 0.30 m and 0.34 m, adjustable with body scale; shoulder height approximately 1.35 m; permit bounded shoulder/torso rotation and controlled stepping to alternate prevalidated stance poses. Human is an articulated kinematic surrogate with collision geometry; no skeletal muscle or biofidelity claims. Human postures and each nominal flexible-task grasp/approach/release goal must pass actual multi-seed or deterministic IK/path validation for each designated executor before the scene is frozen. Move bins/stances modestly if needed and version the layout; do not simply declare unreachable goals feasible. Capability table must be derived from validated pose library and dynamic checks. Preserve at least three flexible tasks that both agents can truly execute and two independent operations with no fixture conflict.

Component masses below are synthetic initial test masses (kg), selected far below arm payload envelope; graspability also depends on actual gripper aperture, contact and friction. All rigid objects have finite mass/inertia from declared geometry. Compartments shall be sized to leave clearance for actual gripper/hand collisions; the fabrication abstraction explicitly excludes screw threading, material deformation and high-precision press-fit forces.

| Part ID | Initial envelope and mass | Physical intent |
|---|---|---|
| base | 0.20 × 0.15 × 0.018 slab + raised grip; 0.20 kg | base with passive locator pockets |
| left/right block | each 0.045 × 0.040 × 0.040; 0.06 kg | separate raised supports, placed into corresponding base seats |
| retention tabs 1/2 | each max 0.040 × 0.025 × 0.015; 0.015 kg | placed in exposed pockets adjacent to supports; placement surrogate for fastening |
| inserts 1/2 | each max 0.030 × 0.025 × 0.015; 0.012 kg | staged individually then moved into pockets under the cover |
| cover | 0.17 × 0.12 × 0.012 plate + raised grip; 0.12 kg | rests on support tops; ensure target supports same elevation |

Base and cover may use compound collision geometry to represent clear pockets/open guides, avoiding intersecting colliders and impossible placements. Each target pose has its own position, orientation, support body and designated contact allowances. Avoid tight threads, magnets, snap-fit models or welded attachments presented as physically validated mechanics. Table/building geometry fixed; objects dynamic except honest documented human grasp constraint mode, which must be identified in trace and not confused with robot contact grasp.

## Task graph and verification

A task is successful only when physical postconditions and prerequisite/ownership conditions hold at a verification window (default 0.5 seconds simulated). Explicit task substages, attempt IDs, failure outcomes and physical source/target IDs are part of the scenario manifest. Resource reservations are atomic across a task, released on terminal result or safe cancellation. Collision clearance is a separate dynamic constraint even for disjoint resource locks.

| ID | Operation | Depends on | Eligible nominally | Exclusive resources | Physical verification |
|---|---|---|---|---|---|
| A1 | Place base in jig | — | H/R | base jig, base | base within pose tolerance, rests in jig, unheld |
| A2 | Stage cover in cover jig | — | H/R | cover jig, cover | cover within target pose, rests in jig, unheld |
| A3 | Seat left block | A1 | H/R | base jig, left block | placed in left target on base, unheld; base remains seated |
| A4 | Seat right block | A1 | H/R | base jig, right block | placed in right target on base, unheld; base remains seated |
| A5 | Stage two inserts | A2 | H/R | cover jig, insert 1/2 | both inserts in two named staging pockets adjacent to lid, each unheld; cover remains seated |
| A6 | Seat retention tabs | A3,A4 | H initially | base jig, tab 1/2 | both tabs seated in named targets; blocks remain seated. No thread/fastening-strength claim |
| A7 | Install inserts and fit cover | A5,A6 | H/R | both jigs, cover, insert 1/2 | both inserts moved individually into base, then cover placed on supports; all parts stay seated and are unheld |
| A8 | Inspect assembly | A7 | H initially | base jig, assembly | inspect observation of assembly and verify complete, stable, all constituent IDs at targets and no unexpected displacement |

The H-only capabilities of A6 and A8 are experimental process rules, not claims that real robots cannot perform them. Stage A5 inserts next to cover so A7 does not require lifting unstable loose inserts as a unit. A7 can contain three successive manipulation substages under the same locks. For validation, check insert poses before covering; in robot policy observations, occlusion may hide their current state after covering. A8 physical verifier can inspect hidden ground truth to label outcome, but the agent's inspection observations are limited. No magically moved or attached parts. The primary scenario begins with one kit; multi-unit runs may repeat sequentially with physical reset/return explicitly modeled or use separate validated physical stations, and each unit receives a stable ID.


## Physical execution modes and constraints

- Clock: initial 2 ms physics, 10 ms robot controller, 20 ms human target update, decision event triggers plus 100 ms periodic observation/monitor interval. Safety geometric checks run every physics step or use a proven conservative swept interval. Render may run independently at 30 FPS or more. Distinguish wall time and simulation time.
- Physical postcondition target: position <= 0.010 m, orientation shortest equivalent rotation <= 5 degrees (allow declared object symmetries), translational speed <= 0.02 m/s and angular speed <= 0.1 rad/s during final 0.5 s; contact with correct support, no gripper ownership. Smaller part pockets may impose stricter pose/fit clearances. Use relative pose to fixture or assembly, not global target alone. Check no part penetrations beyond contact tolerance.
- Robot: validate IK for pregrasp, grasp, lift, transit, place, release and retreat. Gripper configured from licensed asset; maximum payload and joint limits from official model/reference; speeds/accelerations conservative and configurable. Initial motion caps 0.5 rad/s joints and 0.20 m/s TCP near shared workspace (research assumptions, not physical safety guarantees). No teleporting robot joint states during execution.
- Human: motion via IK and bounded target speeds. All relevant human geometry follows movement; human reach restrictions and stance poses enforced. Distinguish contact grasp from a documented idealized attachment for the human, if used. Avoid unrealistic powered collision impulses by using kinematic motion only within conservative clearance; human contact forces are not a biomechanical measure.
- Reservation: one executor cannot be assigned conflicting tasks; handover may be a coordinated two-agent subtask with explicit locks for both participants and the object. Do not count a handover between decision leaders as object transfer. A safe staged handover is pad place/release followed by pickup after verified readiness. Direct contact handover remains conditional on testing and must never double-own an object.
- Safety: use continuous/conservative checks where feasible, robot and human collision proxies, static/dynamic obstacles, joint/workspace bounds, and stop/replan. Initial simulated stop/slow threshold 0.10/0.20 m between unplanned human/robot geometry; distinguish intentional gripper/object interactions and approved staged handover. Thresholds are test conditions, not any standard-derived safe separation for real use.
- No task success upon timer alone. Dwell or probabilistic error process may produce a failure, or trigger bounded intervention; actual perturbation must be reflected in world state or task verification. Timeouts terminate, retry, or reassign with reason. Before changing executor release or recover object safely; do not drop reservation while unsafe. Maximum three attempts per task and 600 s episode for primary protocol, configurable with version and reason.

## Control, uncertainty and observers

A human behaviour model may sample private readiness, speed, proficiency and fatigue variables with calibrated or synthetic dynamics. Policy receives an observation with timestamps, visible progress, measured durations, controller outcomes, fixture status and human requests/delays/noise. The robot estimator derives beliefs causally. Human proposals and robot proposals are computed independently; authority policy chooses decision leader using accessible observations, expected utility/risk, switching cost and hysteresis. Leader does not imply executor. Feasible assignment alternatives and rejected causes logged; decision triggers include ready task, completion, stop, failed grasp, new observation and interruption. No policy sees future durations/perturbations, true private human values or hidden outcome labels. Safety and task verification may access actual physical truth through explicitly restricted runtime components.

Key exogenous RNG streams are worker profile, arrival, interruption, disturbance and sensor noise; task/attempt-specific streams for failure and sampled process variation, with agent key when the physical event depends on agent. No order-dependent global draws shared across policies. Keep policy exploration stream distinct. Persist scene/model IDs, seeds, versions, input and config hashes.

## Controlled research conditions

| Factor | Example levels (provisional) | Purpose |
|---|---|---|
| Human tempo | calibrated worker timing prior / held-out worker; synthetic slow/fast sensitivity | uncertainty and performance learning |
| Fatigue/workload | none / gradual accumulation / recovery on rest | allocation and leadership sensitivity; latent synthetic stress test |
| Interruption | none / 10 s pause at fixed timestamp / variable sampled pause | reaction to observed availability |
| Grasp disturbance | none / bounded targeted object perturbation at declared task/attempt | physical failure recovery and reassignment |
| Shared-space obstacle | none / obstacle enters clear region at fixed time | feasibility and replanning |
| Observation uncertainty | ideal / noise/delay/dropout declared per channel | belief-update and robustness |
| Human/robot preference mismatch | low/high disagreement parameters | authority and switching analysis |
| Time pressure | normal / reduced objective deadline | risk-sensitive decisions |
| Held-out changes | new pose/layout/profile seeds | generalization; no final test-set hyperparameter selection |

Disturbances must be contact-consistent and logged; do not force failure by changing a label after an otherwise verified physical operation. Include deterministic nominal cases and paired stochastic trials. Freeze levels from feasibility pilot and research protocol before comparative final evaluation.

