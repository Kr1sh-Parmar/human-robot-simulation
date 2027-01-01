# Human motion surrogate (Phase 4A)

The human scene is C:\HRC\hrc-lab-studio\assets\workcells\assembly_human_v1.xml.
It includes the unmodified assembly scene and adds synthetic human geometry.
The controller is src/hrc_studio/human/motion.py.

## Fidelity and scope

- Fixed standing stance: torso center (0.32,-0.59,0); moved forward 0.06 m from the original nominal stance to permit reachable source targets while keeping feet outside the bench. Left shoulder anchor (0.08,-0.59,1.35) m. Two articulated links are 0.32 and 0.35 m, chosen as nominal synthetic anthropometry. Right arm and torso remain fixed.
- A two-link analytic IK computes an elbow circle for the requested wrist point. Candidate swivel positions are checked against shoulder elevation, elbow flexion, maximum reach and physical collision geometry. Link segment orientations use quaternions, and the chain is interpolated by spherical interpolation while keeping link lengths exact.
- Geometry: human torso, head, limbs, feet and palm contain explicit MuJoCo collision shapes. Active upper arm, forearm and wrist use mocap bodies, meaning their motion is kinematic rather than driven by muscle/torque dynamics. Dynamic scene components respond to physical contacts. Static-to-static geometry clearance is tested using native MuJoCo geomDistance, even where native static contact filtering applies.
- Default motion cap is 0.20 m/s endpoint speed measured between 20 ms commanded pose updates (4 mm max). Physics timestep is 2 ms. Motion refuses unsupported reach, limits, colliding postures, discontinuous representations and detected unexpected penetration. Collision checks sample every kinematic update; they do not certify continuous swept clearance or industrial safety.
- Human grip is an explicit **ideal native weld** for each named rigid component. The controller activates it only when the hand is near the declared grasp point, the free component is sufficiently stationary/upright, and no conflicting robot contact is detected. Only one component may be welded at a time. MuJoCo physically integrates the carried part and its contacts; no live free-body state is reassigned. The predicted carried pose is changed only in a private scratch scene for geometry tests. Release disables the weld and restores unconstrained rigid-body physics.
- Ideal attachment is a synthetic handling mechanism and provides no human grasp-force, muscle, injury-risk or real biomechanical claims. Gripper fingers and wrist orientation are abstracted. Nominal human grip orientation is world upright, so tilted parts may be refused. No walking or bimanual motion is implemented. Human contact force is not an anatomical measurement.
- Tested task capability: A1 place base in jig, followed by A3 seat left block on actual assembled base; both used native physical components and explicit 0.5 s settled support/pose verification. Other declared design goals remain unverified; fixed stance rejects unreachable cover/insert/tab source targets. Do not infer A2/A4-A8 capability from the tested subset.

## API

    from hrc_studio.human.motion import HumanMotion, human_workcell_backend
    backend = human_workcell_backend()
    human = HumanMotion(backend)
    candidate = human.solve([.2,-.09,.988])
    motion_result = human.move_to([.08,-.59,.9])  # executes physical steps
    human.grasp("base")  # only after physically moving to human.grasp_target("base")
    human.transport([0,-.18,1.05])
    human.release()

The methods return results with success/reason and consumed ticks. iter_move_to and iter_transport yield real snapshots per motion update and end with a HumanMotionResult via StopIteration.value. All run against the provided shared backend. They do not schedule concurrent agents; an orchestrator must serialize updates or coordinate a common physics tick.

Held part state is the native equality activation state exposed by held_parts; reset restores initial unheld status and home mocap position.

## Reproduce

    .\.venv\Scripts\python.exe -m pytest -q tests/test_human_motion.py

Three tests passed on the project runtime. Reach, joint limits, actual geometry collision refusal, live stepping, reset and A1/A3 stable physical support were checked. A1 target (0,-.18,.919) and achieved (-1.29e-8,-.18000035,.91899574) m; A3 target (-.05200001,-.18000035,.94799574) and achieved (-.05200026,-.18000069,.94798857) m in the measured execution. Each placement was retained after release. Max observed commanded endpoint displacement in the sequential nominal path was below 4 mm per 20 ms update. An additional physical handover-pad placement of left_block settled at (.22999973,-.30000016,.92999574) m against target (.23,-.3,.93) m.

These are synthetic simulator measurements with kinematic human and ideal attachment assumptions. Closed-loop collaborative autonomy and relative human/robot safety remain later phases.
