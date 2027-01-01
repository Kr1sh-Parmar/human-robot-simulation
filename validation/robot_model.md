# Phase 3A — Panda FER robot model validation

**Status:** Native model and nominal forward kinematics verified.  
**Date:** 2026-12-18  
**Scope:** Seven-axis Franka Emika Panda arm, parallel gripper and mounted workcell instance. No hardware control, motion planning, physical grasping, trajectory tracking, payload accuracy or industrial safety claim.

## Sources and independence

- Actual MuJoCo model: licensed Google DeepMind Menagerie Franka Panda asset, commit c78175e250ba36b0c131b8886bdce64eb77bb22a, unchanged original files under assets/robots/franka_emika_panda. See docs/provenance.md.
- Independently acquired manufacturer reference: https://github.com/frankarobotics/franka_ros/tree/35e1f654426e04bc9f83b73af4ab68a3fb145c84/franka_description/robots (official noetic-devel commit 35e1f654426e04bc9f83b73af4ab68a3fb145c84).
- Source files copied from that checkout into validation/references/franka_ros_35e1f65: franka_arm.xacro, franka_hand.xacro, franka_robot.xacro, panda.urdf.xacro, joint_limits.yaml plus upstream Apache-2.0 LICENSE and NOTICE. Files preserved unchanged. Hashes included in robot_model_metrics.json. The reference snapshot supplies nominal arm joint origins, axis and hand orientation separately from MuJoCo's compiled model.
- Manufacturer FER mechanical limits: https://frankarobotics.github.io/docs/robot_specifications.html#limits-for-franka-emika-robot-fer . Use FER limits specifically; the FR3 table describes a different hardware generation.

Reference FK uses homogeneous matrices directly from the independent manufacturer description, with each fixed origin composed as translation, local X rotation and then the joint's local Z rotation. Reference data are not extracted from the MuJoCo model. Native FK uses actual MuJoCo mj_kinematics on an isolated scratch MjData with the same commanded joint positions. The independently assembled geometric Jacobian is compared to actual mj_jacBody, and its positional terms also checked by central differences. The two models' common nominal robot design is expected to agree. This is software/model consistency validation against manufacturer design geometry, not measured real-arm calibration.

## Nominal reference geometry and limits

| Arm joint | Origin XYZ from predecessor (m) | Fixed roll | Angle range (rad) | Max velocity (rad/s) | Max acceleration (rad/s²) | Torque magnitude (Nm) |
|---|---|---|---|---:|---:|---:|
| 1 | (0, 0, 0.333) | 0 | [-2.8973, 2.8973] | 2.175 | 15 | 87 |
| 2 | (0, 0, 0) | -pi/2 | [-1.7628, 1.7628] | 2.175 | 7.5 | 87 |
| 3 | (0, -0.316, 0) | pi/2 | [-2.8973, 2.8973] | 2.175 | 10 | 87 |
| 4 | (0.0825, 0, 0) | pi/2 | [-3.0718, -0.0698] | 2.175 | 12.5 | 87 |
| 5 | (-0.0825, 0.384, 0) | -pi/2 | [-2.8973, 2.8973] | 2.610 | 15 | 12 |
| 6 | (0, 0, 0) | pi/2 | [-0.0175, 3.7525] | 2.610 | 20 | 12 |
| 7 | (0.088, 0, 0) | pi/2 | [-2.8973, 2.8973] | 2.610 | 20 | 12 |

All seven reference axes are local +Z. Flange translation from link7 is (0,0,0.107) m. Hand yaw relative to flange is -pi/4. Manufacturer nominal hand TCP offset from hand frame is (0,0,0.1034) m. Flange and TCP are virtual frames computed from the native hand transform because the Menagerie model has no separate named native body at these frames. The model's independent arm links and hand are directly compared.

Native inspection confirms seven hinge joints, two slide fingers, nine generalized arm/gripper positions and velocities and eight actuators in the standalone scene. The arm actuators use position feedback (affine force law), unit gear and force caps equal to the reference torque magnitudes. Both finger joint coordinates span 0–0.04 m and the model has a coupled finger equality and a tendon-based eighth actuator (command range 0–255, force range -100–100 N). These are native simulation settings and not a certified gripper force characteristic. Native allocator/trajectory code in a later batch must explicitly enforce joint velocity and acceleration limits; the static checks do not establish dynamic adherence.

## Test design and measured results

- NumPy seed 20261218, 20 deterministic configurations drawn inside a 10% margin from each FER angle limit. A reference geometric Jacobian rank filter retains minimum singular value greater than 0.02 (mixed linear/angular units; sampling criterion only).
- Standalone licensed Panda and prefixed Panda attached in assets/workcells/assembly_v1.xml both compiled using MuJoCo 3.3.7. Native pose calls use scratch data exclusively. Mounted frames compared after expressing them in the base frame.
- Each sampled pose compared every arm-link and hand frame plus virtual flange/TCP against the independent reference. Position test element tolerance 1e-8 m; rotation matrix element tolerance 1e-7. Native hand Jacobian element tolerance 1e-8. Mounted and standalone transform element tolerance 1e-10. All passed.
- Measured 20-pose minimum reference singular value: 0.030512495822285414.
- Maximum position Euclidean error: 6.923611508150807e-16 m.
- Maximum rotation matrix Frobenius error: 4.9384094403675605e-8, consistent with the rounded hand quaternion in the original asset.
- Maximum absolute native versus independent Jacobian element error: 2.7755575615628914e-15.
- Maximum standalone vs mounted base-relative transform Frobenius error: 2.992586547019258e-16.
- All 9 unit/integration tests passed, no skipped tests. Actual test duration 1.199 seconds on project development environment.

Full per-pose values and source hashes are in robot_model_metrics.json. These samples are kinematic configurations only; they are not a collision-free motion set, workspace feasibility proof, or manipulation benchmark.

## Reproduction

From C:\HRC\hrc-lab-studio with the pinned project Python:

    $env:PYTHONPATH = "$PWD\src"
    .\.venv\Scripts\python.exe -m unittest discover -s tests -p test_robot_model.py -v
    .\.venv\Scripts\python.exe validation\verify_robot_model.py

## Remaining work

Phase 3B needs collision-aware inverse kinematics, path planning, time parameterization, tracking, speed and acceleration checks. Phase 3C needs physically verified grasps, carry, release, placement and recovery. Native model geometry/inertia, collision approximations, contact handling, sensing and controls differ from a measured physical Panda. No real-world robot calibration or safety compliance established by this phase.
