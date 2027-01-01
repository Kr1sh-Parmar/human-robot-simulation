"""Franka Emika Panda (FER) reference kinematics from official ROS description.

Reference geometry from franka_ros noetic-devel commit
35e1f654426e04bc9f83b73af4ab68a3fb145c84 and the FER control interface
specification. See validation/robot_model.md. Uses NumPy matrix products
independent of MuJoCo forward kinematics.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np


@dataclass(frozen=True, slots=True)
class PandaJointLimit:
    lower_rad: float
    upper_rad: float
    velocity_rad_s: float
    acceleration_rad_s2: float
    torque_nm: float


FER_LIMITS = (
    PandaJointLimit(-2.8973, 2.8973, 2.175, 15., 87.),
    PandaJointLimit(-1.7628, 1.7628, 2.175, 7.5, 87.),
    PandaJointLimit(-2.8973, 2.8973, 2.175, 10., 87.),
    PandaJointLimit(-3.0718, -0.0698, 2.175, 12.5, 87.),
    PandaJointLimit(-2.8973, 2.8973, 2.610, 15., 12.),
    PandaJointLimit(-0.0175, 3.7525, 2.610, 20., 12.),
    PandaJointLimit(-2.8973, 2.8973, 2.610, 20., 12.),
)
FINGER_POSITION_RANGE_M = (0.0, 0.04)

# Table from manufacturer franka_arm.xacro, not from compiled MuJoCo arrays.
# URDF fixed origin is a translation followed by an x-axis rotation. Each
# arm joint rotates about +z of that resulting local joint frame.
ORIGINS_XYZ_M = (
    (0., 0., 0.333),
    (0., 0., 0.),
    (0., -0.316, 0.),
    (0.0825, 0., 0.),
    (-0.0825, 0.384, 0.),
    (0., 0., 0.),
    (0.088, 0., 0.),
)
ORIGINS_ROLL_RAD = (
    0., -math.pi/2, math.pi/2, math.pi/2,
    -math.pi/2, math.pi/2, math.pi/2,
)
FLANGE_TRANSLATION_M = (0., 0., 0.107)
HAND_YAW_RAD = -math.pi / 4
# Manufacturer's nominal hand TCP offset; not an actual grasp predicate.
TCP_TRANSLATION_M = (0., 0., 0.1034)


def _positions(q: Iterable[float]) -> np.ndarray:
    q = np.asarray(tuple(q), dtype=float)
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError("Expected seven finite arm joint positions")
    return q


def _translation(v: tuple[float, float, float]) -> np.ndarray:
    t = np.eye(4)
    t[:3, 3] = v
    return t


def _rotation_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1., 0., 0., 0.], [0., c, -s, 0.], [0., s, c, 0.], [0., 0., 0., 1.]])


def _rotation_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0., 0.], [s, c, 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]])


def forward_kinematics(q: Iterable[float]) -> dict[str, np.ndarray]:
    """Nominal base-relative transforms for arm links, flange, hand and TCP.

    This mathematical FK permits any finite configuration. Joint limit,
    collision and trajectory feasibility are separate requirements.
    """
    q = _positions(q)
    frames = {"link0": np.eye(4)}
    t = np.eye(4)
    for i, (origin, roll, angle) in enumerate(zip(ORIGINS_XYZ_M, ORIGINS_ROLL_RAD, q, strict=True), 1):
        t = t @ _translation(origin) @ _rotation_x(roll) @ _rotation_z(float(angle))
        frames[f"link{i}"] = t
    frames["flange"] = t @ _translation(FLANGE_TRANSLATION_M)
    frames["hand"] = frames["flange"] @ _rotation_z(HAND_YAW_RAD)
    frames["tcp"] = frames["hand"] @ _translation(TCP_TRANSLATION_M)
    return frames


def arm_jacobian(q: Iterable[float], *, frame: str = "hand") -> np.ndarray:
    """Base-relative endpoint geometric Jacobian, linear then angular rows."""
    if frame not in {"flange", "hand", "tcp"}:
        raise ValueError("Jacobian frame must be flange, hand or tcp")
    f = forward_kinematics(q)
    p = f[frame][:3, 3]
    result = np.empty((6, 7))
    for i in range(7):
        joint = f[f"link{i + 1}"]
        axis = joint[:3, 2]
        result[:3, i] = np.cross(axis, p - joint[:3, 3])
        result[3:, i] = axis
    return result


def comparison_poses(count: int = 20, *, seed: int = 20261218) -> tuple[np.ndarray, ...]:
    """Deterministic reference poses inside 10% joint-range margins.

    Reject numerically near-singular configurations using the independent
    hand Jacobian's smallest singular value, with a mixed-unit threshold
    of 0.02 solely as a sampling criterion. These kinematic poses are not
    claimed collision-free or executable trajectories.
    """
    if type(count) is not int or count < 1:
        raise ValueError("count must be positive integer")
    low = np.array([v.lower_rad for v in FER_LIMITS])
    high = np.array([v.upper_rad for v in FER_LIMITS])
    margin = (high - low) * 0.1
    rng = np.random.default_rng(seed)
    poses = []
    for _ in range(count * 100):
        q = rng.uniform(low + margin, high - margin)
        if np.linalg.svd(arm_jacobian(q), compute_uv=False)[-1] > 0.02:
            q.setflags(write=False)
            poses.append(q)
        if len(poses) == count:
            return tuple(poses)
    raise RuntimeError("Insufficient non-singular reference poses")


class PandaNativeModel:
    """Resolve named Panda coordinates and audit native model structure.

    The optional prefix supports a Panda attached to another scene. This
    inspector owns a scratch data object for offline FK and does not alter
    a caller's live world. No motion controller or safety claim is implied.
    """

    def __init__(self, model, *, prefix: str = ""):
        import mujoco

        if not isinstance(model, mujoco.MjModel):
            raise TypeError("Expected a compiled MuJoCo MjModel")
        self._mj = mujoco
        self._model = model
        self._scratch = mujoco.MjData(model)
        self.prefix = prefix
        obj = mujoco.mjtObj

        def ids(kind, names):
            result = tuple(mujoco.mj_name2id(model, kind, prefix + name) for name in names)
            if any(i < 0 for i in result) or len(set(result)) != len(result):
                raise ValueError(f"Missing or duplicate Panda names for prefix {prefix!r}: {names}")
            return result

        self.arm_joint_ids = ids(obj.mjOBJ_JOINT, [f"joint{i}" for i in range(1, 8)])
        self.finger_joint_ids = ids(obj.mjOBJ_JOINT, ["finger_joint1", "finger_joint2"])
        self.arm_actuator_ids = ids(obj.mjOBJ_ACTUATOR, [f"actuator{i}" for i in range(1, 8)])
        self.gripper_actuator_id = ids(obj.mjOBJ_ACTUATOR, ["actuator8"])[0]
        self.link_ids = ids(obj.mjOBJ_BODY, [f"link{i}" for i in range(8)])
        self.hand_body_id = ids(obj.mjOBJ_BODY, ["hand"])[0]
        self.finger_body_ids = ids(obj.mjOBJ_BODY, ["left_finger", "right_finger"])
        self.tendon_id = ids(obj.mjOBJ_TENDON, ["split"])[0]
        self.arm_qpos_indices = tuple(int(model.jnt_qposadr[i]) for i in self.arm_joint_ids)
        self.arm_dof_indices = tuple(int(model.jnt_dofadr[i]) for i in self.arm_joint_ids)
        self.finger_qpos_indices = tuple(int(model.jnt_qposadr[i]) for i in self.finger_joint_ids)
        self._check_model()

    def _check_model(self):
        """Fail early on unexpected axes, limits, transmissions or actuators."""
        m, mj = self._model, self._mj
        at = np.testing.assert_allclose
        for i, (j, a, expected) in enumerate(zip(
            self.arm_joint_ids, self.arm_actuator_ids, FER_LIMITS, strict=True), 1):
            if (m.jnt_type[j] != mj.mjtJoint.mjJNT_HINGE
                or not m.jnt_limited[j] or not m.actuator_ctrllimited[a]
                or not m.actuator_forcelimited[a]
                or m.actuator_trntype[a] != mj.mjtTrn.mjTRN_JOINT
                or int(m.actuator_trnid[a, 0]) != j
                or int(m.jnt_bodyid[j]) != self.link_ids[i]):
                raise ValueError(f"Unexpected Panda arm joint/actuator structure: joint{i}")
            at(m.jnt_axis[j], [0., 0., 1.], atol=1e-10, rtol=0)
            at(m.jnt_pos[j], [0., 0., 0.], atol=1e-10, rtol=0)
            at(m.jnt_range[j], [expected.lower_rad, expected.upper_rad], atol=1e-10, rtol=0)
            at(m.actuator_ctrlrange[a], m.jnt_range[j], atol=1e-10, rtol=0)
            at(m.actuator_forcerange[a], [-expected.torque_nm, expected.torque_nm], atol=1e-10, rtol=0)
            at(m.actuator_gear[a], [1., 0., 0., 0., 0., 0.], atol=1e-10, rtol=0)
            # Menagerie actuator is a position-controlled affine force law.
            gain = float(m.actuator_gainprm[a, 0])
            if gain <= 0 or m.actuator_biasprm[a, 2] >= 0:
                raise ValueError(f"Invalid Panda position actuator: joint{i}")
            at(m.actuator_biasprm[a, :2], [0., -gain], atol=1e-10, rtol=0)
        for j, body in zip(self.finger_joint_ids, self.finger_body_ids, strict=True):
            if m.jnt_type[j] != mj.mjtJoint.mjJNT_SLIDE or not m.jnt_limited[j] or m.jnt_bodyid[j] != body:
                raise ValueError("Unexpected Panda finger joint")
            at(m.jnt_axis[j], [0., 1., 0.], rtol=0, atol=1e-10)
            at(m.jnt_range[j], FINGER_POSITION_RANGE_M, rtol=0, atol=1e-10)
        a = self.gripper_actuator_id
        if (m.actuator_trntype[a] != mj.mjtTrn.mjTRN_TENDON
            or m.actuator_trnid[a, 0] != self.tendon_id
            or not m.actuator_ctrllimited[a] or not m.actuator_forcelimited[a]):
            raise ValueError("Unexpected Panda gripper transmission")
        at(m.actuator_ctrlrange[a], [0., 255.], atol=1e-10, rtol=0)
        at(m.actuator_forcerange[a], [-100., 100.], atol=1e-10, rtol=0)
        equality_present = any(
            m.eq_type[k] == mj.mjtEq.mjEQ_JOINT and
            {int(m.eq_obj1id[k]), int(m.eq_obj2id[k])} == set(self.finger_joint_ids)
            for k in range(m.neq)
        )
        if not equality_present:
            raise ValueError("Panda finger coupling equality is absent")

    def native_forward_kinematics(self, q: Iterable[float]) -> dict[str, np.ndarray]:
        """Run actual engine kinematics on an isolated scratch state.

        Return base-relative poses; the world mounting transform is canceled.
        No stepping or controller dispatch occurs.
        """
        q = _positions(q)
        for angle, limit in zip(q, FER_LIMITS, strict=True):
            if not limit.lower_rad <= angle <= limit.upper_rad:
                raise ValueError("Native FK pose outside FER joint range")
        m, d, mj = self._model, self._scratch, self._mj
        mj.mj_resetData(m, d)
        d.qpos[list(self.arm_qpos_indices)] = q
        mj.mj_kinematics(m, d)

        def world(body):
            t = np.eye(4)
            t[:3, :3] = d.xmat[body].reshape(3, 3)
            t[:3, 3] = d.xpos[body]
            return t

        base_inv = np.linalg.inv(world(self.link_ids[0]))
        result = {f"link{i}": base_inv @ world(body) for i, body in enumerate(self.link_ids)}
        result["hand"] = base_inv @ world(self.hand_body_id)
        # The nominal flange/TCP are virtual frames not native MuJoCo bodies.
        result["flange"] = result["hand"] @ _rotation_z(-HAND_YAW_RAD)
        result["tcp"] = result["hand"] @ _translation(TCP_TRANSLATION_M)
        return result
