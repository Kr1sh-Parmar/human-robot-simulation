"""Narrow, stage-gated overlap candidate for the version-2 assembly layout.

This trusted admission proof is deliberately not a general motion planner. It
allows only the tail of A1 (human retreat/park after actual base release) and
A2 (robot cover staging) to overlap. Whole-arm envelope and independent live
separation monitoring are required before and throughout the overlap.
"""
from __future__ import annotations
from dataclasses import dataclass
import math

import mujoco as mj
import numpy as np

from .graph import BASE
from .verification import verify_placement
from .workspace import _HUMAN_ARM_GEOMS, HUMAN_PARK_BOUNDARY_Y_M
from ..robot.parking import is_robot_parked


@dataclass(frozen=True, slots=True)
class OverlapAdmission:
    admitted: bool
    reason: str
    clearance_m: float | None = None


def retreat_envelope(backend) -> bool:
    """Native left-arm collision projection; reject stale mocap and active grip.

    This is the same conservative y boundary as the existing idle proof, but
    allows the verified A1 final park corridor. The caller must enforce the
    controller identity/stage and forbid new human commands until A2 ends.
    """
    model, data = backend.model, backend.data
    hand = None
    for bname, gname, gtype in _HUMAN_ARM_GEOMS:
        b = mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,bname)
        g = mj.mj_name2id(model,mj.mjtObj.mjOBJ_GEOM,gname)
        if b < 0 or g < 0 or model.geom_bodyid[g] != b or model.geom_type[g] != int(gtype):
            return False
        if not (model.geom_contype[g] or model.geom_conaffinity[g]):
            return False
        mid = int(model.body_mocapid[b])
        if mid < 0:
            return False
        pos, quat = data.mocap_pos[mid], data.mocap_quat[mid]
        center, rot, size = data.geom_xpos[g], data.geom_xmat[g].reshape(3,3), model.geom_size[g]
        if not all(np.isfinite(x).all() for x in (pos, quat, center, rot, size, data.xpos[b], data.xquat[b])):
            return False
        if not np.allclose(pos,data.xpos[b],atol=1e-8,rtol=0) or not (
                np.isclose(np.linalg.norm(quat),1.,atol=1e-7,rtol=0) and
                np.isclose(abs(np.dot(quat,data.xquat[b])),1.,atol=1e-7,rtol=0)):
            return False
        cap = 0. if gtype == mj.mjtGeom.mjGEOM_SPHERE else abs(float(rot[1,2]))*float(size[1])
        if size[0] <= 0 or center[1]+cap+size[0] > HUMAN_PARK_BOUNDARY_Y_M:
            return False
        if bname == "human_hand": hand = pos
    grasps=[i for i in range(model.neq) if (model.eq(i).name or "").startswith("human_grasp_")]
    if not grasps or any(data.eq_active[i] for i in grasps) or hand is None:
        return False
    # Exact nominal park segment with a conservative 5 mm tolerance. Do not
    # accept merely a front-side wrist pose with an arbitrary future trajectory.
    a=np.array([.08,-.44,1.15]); v=np.array([.08,-.59,1.08])-a
    t=float(np.dot(hand-a,v)/np.dot(v,v))
    return -.005/np.linalg.norm(v) <= t <= 1.+.005/np.linalg.norm(v) and np.linalg.norm(hand-(a+np.clip(t,0,1)*v)) <= .005


def a1_tail_continuation(backend, *, human_controller) -> bool:
    """After admission, reject an altered controller stage, pose, or custody."""
    from ..human.execution import HumanTaskController
    if type(human_controller) is not HumanTaskController or human_controller.backend is not backend or human_controller.task_id!="A1":
        return False
    status=human_controller.status
    return (not status.held_parts and status.state in ("running","completed") and
            status.stage in ("park","settle") and retreat_envelope(backend))


def admit_a1_a2_tail(backend, *, layout: str, human_controller, safety_reading,
                     robot_idle: bool, held_parts: tuple[str,...]) -> OverlapAdmission:
    """Return an explicit deny reason for the one supported overlap pattern.

    Must be called on the current trusted backend before atomic A2 dispatch.
    Graph dependency, task/agent capability, fixture locks, interruption and
    safety gates remain separate hard requirements. No policy sees private data.
    """
    from ..human.execution import HumanTaskController
    from .safety import SafetyReading
    if layout != "assembly_human_v2.xml" or backend.model.names.split(b"\0",1)[0] != b"hrc_assembly_human_v2":
        return OverlapAdmission(False,"layout not validated for tail overlap")
    if type(human_controller) is not HumanTaskController or human_controller.backend is not backend or human_controller.task_id != "A1":
        return OverlapAdmission(False,"unvalidated human controller")
    status=human_controller.status
    if status.state != "running" or status.stage != "park":
        return OverlapAdmission(False,"A1 has not entered final park segment")
    if held_parts or status.held_parts:
        return OverlapAdmission(False,"part custody remains")
    if robot_idle is not True:
        return OverlapAdmission(False,"robot not idle")
    if not isinstance(safety_reading,SafetyReading) or safety_reading.tick!=backend.tick or not safety_reading.permit_motion:
        return OverlapAdmission(False,"stale or stopped supervision")
    d=safety_reading.human_robot_distance_m
    if d is None or not math.isfinite(d) or d < .20:
        return OverlapAdmission(False,"insufficient initial clearance",d)
    if not retreat_envelope(backend):
        return OverlapAdmission(False,"whole-arm retreat envelope not proven",d)
    if not is_robot_parked(backend):
        return OverlapAdmission(False,"initial robot park not proven",d)
    if not verify_placement(BASE,backend.snapshot(),held_parts=frozenset(held_parts)).passed:
        return OverlapAdmission(False,"base not physically released and supported",d)
    return OverlapAdmission(True,"A1 released in verified retreat corridor; A2 may begin",d)

