"""Conservative, trusted workspace admission for the assembly workcell.

The planner permits one shared-volume task/controller at a time until an
independent trajectory-pair experiment demonstrates safe concurrency. This is
an admission gate, not a substitute for native path planning or the live
protective supervisor. Policy scores cannot relax it.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Iterable

import mujoco as mj
import numpy as np

from ..core.contracts import ActionCandidate, PhysicsSnapshot
from .graph import AGENTS, HUMAN, ROBOT, TaskGraph

# Known idle wrist positions for the initial and completed-task human arm.
# All three actuated human collision geoms must remain entirely on the front
# side of the worktop (world y = -0.44 m) in the dedicated park envelope.
HUMAN_IDLE_WRISTS_M = ((.08, -.59, .68), (.08, -.59, 1.08))
HUMAN_PARK_TOLERANCE_M = .005
HUMAN_PARK_BOUNDARY_Y_M = -.44
_HUMAN_ARM_GEOMS = (
    ("human_upper_arm", "human_upper_geom", mj.mjtGeom.mjGEOM_CAPSULE),
    ("human_forearm", "human_forearm_geom", mj.mjtGeom.mjGEOM_CAPSULE),
    ("human_hand", "human_hand_geom", mj.mjtGeom.mjGEOM_SPHERE),
)


def is_human_parked(backend) -> bool:
    """Check current native idle pose and empty kinematic grip.

    A wrist-only check would admit a rotated elbow into the work area. Use
    complete arm capsule/sphere projections, reject stale derived transforms,
    and require no active human grasp weld. The scheduler separately requires
    no active human task/controller: mocap geometry itself cannot demonstrate
    that an external controller will remain stationary in future.
    """
    m, d = backend.model, backend.data
    wrist = None
    for body_name, geom_name, expected_type in _HUMAN_ARM_GEOMS:
        bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, body_name)
        gid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, geom_name)
        if bid < 0 or gid < 0 or int(m.geom_bodyid[gid]) != bid:
            return False
        if int(m.geom_type[gid]) != int(expected_type) or not (
            m.geom_contype[gid] or m.geom_conaffinity[gid]
        ):
            return False
        mid = int(m.body_mocapid[bid])
        if mid < 0:
            return False
        pos, quat = d.mocap_pos[mid], d.mocap_quat[mid]
        body_pos, body_quat = d.xpos[bid], d.xquat[bid]
        center, rotation = d.geom_xpos[gid], d.geom_xmat[gid].reshape(3, 3)
        size = m.geom_size[gid]
        if not all(np.isfinite(arr).all() for arr in (pos, quat, body_pos, body_quat, center, rotation, size)):
            return False
        # An unforwarded command must not be accepted using yesterday's pose.
        if not np.allclose(pos, body_pos, atol=1e-8, rtol=0) or not (
            np.isclose(np.linalg.norm(quat), 1., atol=1e-7, rtol=0)
            and np.isclose(abs(np.dot(quat, body_quat)), 1., atol=1e-7, rtol=0)
        ):
            return False
        radius = float(size[0])
        cap_extent = 0.0 if expected_type == mj.mjtGeom.mjGEOM_SPHERE else abs(float(rotation[1, 2])) * float(size[1])
        if radius <= 0 or float(center[1]) + cap_extent + radius > HUMAN_PARK_BOUNDARY_Y_M:
            return False
        if body_name == "human_hand":
            wrist = pos
    if wrist is None or not any(np.linalg.norm(wrist - np.asarray(target)) <= HUMAN_PARK_TOLERANCE_M
                                for target in HUMAN_IDLE_WRISTS_M):
        return False
    # This assembly scene requires known human-grasp equalities. Missing
    # equalities make the same park proof inapplicable (fail closed).
    grasp_ids = [i for i in range(m.neq)
                 if (mj.mj_id2name(m, mj.mjtObj.mjOBJ_EQUALITY, i) or "").startswith("human_grasp_")]
    if not grasp_ids or any(bool(d.eq_active[i]) for i in grasp_ids):
        return False
    return True


class WorkspaceAdmissionPlanner:
    """Conservatively arbitrate entry into the shared assembly volume.

    No static pair of task IDs, nonoverlapping fixture locks, or leader
    preference proves that articulated links are disjoint. Active tasks
    retain exclusive workspace access through completion verification and
    recovery. A distinct parking controller also reserves the workspace.
    An idle arm must pass its native park check before the other executor
    enters. Recompute the map before BOTH candidate generation and dispatch
    and after every successful dispatch. The snapshot is trusted private
    input; only rejection reasons enter observations.
    """

    def __init__(self, graph: TaskGraph):
        if not isinstance(graph, TaskGraph):
            raise ValueError("TaskGraph required")
        self.graph = graph

    def runtime_ineligible(
        self, snapshot: PhysicsSnapshot, *, active_agents: Iterable[str],
        robot_parked: bool, human_parked: bool, parking_active: bool = False,
    ) -> dict[tuple[str, str], str]:
        if type(snapshot) is not PhysicsSnapshot:
            raise ValueError("trusted PhysicsSnapshot required")
        if any(type(value) is not bool for value in (robot_parked, human_parked, parking_active)):
            raise ValueError("live park and parking-controller flags must be booleans")
        if isinstance(active_agents, (str, bytes)):
            raise ValueError("active agents must be an iterable of executor IDs")
        active = frozenset(active_agents)
        if not active.issubset(AGENTS):
            raise ValueError("unknown active executor")
        denied: dict[tuple[str, str], str] = {}
        for task in self.graph.tasks:
            for agent in AGENTS:
                reason = None
                if parking_active:
                    reason = "workspace: robot parking movement active"
                elif active:
                    reason = "workspace: exclusive shared volume occupied by " + ", ".join(sorted(active))
                elif agent == HUMAN and not robot_parked:
                    reason = "workspace: robot park pose not verified"
                elif agent == ROBOT and not human_parked:
                    reason = "workspace: human park pose not verified"
                if reason:
                    denied[(task.id, agent)] = reason
        return denied

    def evaluate(self, snapshot: PhysicsSnapshot, candidates: tuple[ActionCandidate, ...], **workspace):
        """Apply the same hard gate without replacing existing reasons."""
        denied = self.runtime_ineligible(snapshot, **workspace)
        return tuple(
            replace(c, feasible=False, rejection_reason=denied[(c.task_id, c.executor_id)])
            if c.feasible and c.kind in {"dispatch", "assign"} and (c.task_id, c.executor_id) in denied
            else c for c in candidates
        )
