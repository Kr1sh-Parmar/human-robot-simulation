"""Workspace admission is independent of scoring and fixture ownership."""
from dataclasses import replace

import mujoco as mj
import numpy as np
import pytest

from hrc_studio.core.contracts import ActionCandidate, PhysicsSnapshot
from hrc_studio.human import human_workcell_backend
from hrc_studio.human.motion import HumanMotion
from hrc_studio.task import assembly_graph, TaskCoordinator, TaskConflict
from hrc_studio.task.workspace import WorkspaceAdmissionPlanner, is_human_parked


def test_workspace_blocks_unverified_pose_and_existing_rejection_survives():
    planner = WorkspaceAdmissionPlanner(assembly_graph())
    a1 = ActionCandidate("A1:human", "assign", "A1", "human")
    a2 = ActionCandidate("A2:robot", "assign", "A2", "robot")
    candidates = a1, a2, replace(a1, action_id="A1:human:blocked", feasible=False,
                                  rejection_reason="missing capability"), ActionCandidate("wait", "wait")
    s = PhysicsSnapshot(0, 0)
    result = planner.evaluate(s, candidates, active_agents=(), robot_parked=False, human_parked=True)
    assert not result[0].feasible and "robot park pose not verified" in result[0].rejection_reason
    assert result[1:] == candidates[1:]
    result = planner.evaluate(s, candidates, active_agents=(), robot_parked=True, human_parked=False)
    assert result[0] == a1
    assert not result[1].feasible and "human park pose not verified" in result[1].rejection_reason
    assert result[2:] == candidates[2:]
    assert planner.evaluate(s, candidates, active_agents=(), robot_parked=True, human_parked=True) == candidates


def test_parking_and_active_recovery_reserve_whole_shared_volume():
    planner = WorkspaceAdmissionPlanner(assembly_graph())
    s = PhysicsSnapshot(0, 0)
    for active in (("human",), ("robot",)):
        denied = planner.runtime_ineligible(s, active_agents=active, robot_parked=True, human_parked=True)
        assert len(denied) == 16
        assert all("exclusive shared volume" in reason for reason in denied.values())
    denied = planner.runtime_ineligible(s, active_agents=(), robot_parked=True, human_parked=True,
                                        parking_active=True)
    assert len(denied) == 16
    assert all("parking movement" in reason for reason in denied.values())
    with pytest.raises(ValueError):
        planner.runtime_ineligible(s, active_agents=("nobody",), robot_parked=True, human_parked=True)
    with pytest.raises(ValueError):
        planner.runtime_ineligible(s, active_agents=(), robot_parked=1, human_parked=True)


def test_atomic_task_dispatch_uses_workspace_runtime_rejections():
    # Real native contact/placement snapshot; no fabricated task receipts.
    b = human_workcell_backend()
    s = b.step(300)
    graph = assembly_graph()
    planner = WorkspaceAdmissionPlanner(graph)
    c = TaskCoordinator(graph, validated_capabilities=(("A1", "human"), ("A2", "robot")))
    kwargs = dict(held_parts=())
    def rejection_map():
        return planner.runtime_ineligible(s, active_agents=c.active_agents, robot_parked=True,
                                           human_parked=is_human_parked(b))
    initial = {a.action_id:a for a in c.candidates(s, runtime_ineligible=rejection_map(), **kwargs)}
    assert initial["A1:human"].feasible and initial["A2:robot"].feasible
    attempt = c.dispatch("A1", "human", s, runtime_ineligible=rejection_map(), **kwargs)
    before = dict(c.reservations)
    candidates = {a.action_id:a for a in c.candidates(s, runtime_ineligible=rejection_map(), **kwargs)}
    assert not candidates["A2:robot"].feasible
    assert "exclusive shared volume" in candidates["A2:robot"].rejection_reason
    with pytest.raises(TaskConflict, match="exclusive shared volume"):
        c.dispatch("A2", "robot", s, runtime_ineligible=rejection_map(), **kwargs)
    assert dict(c.reservations) == before
    c.fail(attempt.id, s, "injected failure")
    with pytest.raises(TaskConflict, match="exclusive shared volume"):
        c.dispatch("A2", "robot", s, runtime_ineligible=rejection_map(), **kwargs)
    c.confirm_safe_release(attempt.id, s, held_parts=(), controllers_safe=True)
    assert c.dispatch("A2", "robot", s, runtime_ineligible=rejection_map(), **kwargs).task_id == "A2"


def test_native_human_park_checks_full_arm_and_active_weld_not_only_wrist():
    b = human_workcell_backend()
    assert is_human_parked(b)
    h = HumanMotion(b)
    # Native geometry fixtures, not credited physical task outcomes. Fold the
    # elbow behind the front plane using the known idle hand target.
    target = np.array([.08, -.59, 1.08])
    pose = h.solve(target, preferred_elbow=[-.22, -.66, 1.25], collision_check=False)
    assert pose.success
    h._write_pose(b.data, pose)
    assert not is_human_parked(b)  # stale native transforms after a command
    mj.mj_forward(b.model, b.data)
    assert is_human_parked(b)
    # Same wrist but elbow protruding onto worktop: a wrist-only check fails.
    pose = h.solve(target, preferred_elbow=[.08, -.28, 1.25], collision_check=False)
    assert pose.success
    h._write_pose(b.data, pose)
    mj.mj_forward(b.model, b.data)
    assert np.allclose(h.wrist, target)
    assert not is_human_parked(b)
    b.reset()
    assert is_human_parked(b)
    grip = mj.mj_name2id(b.model, mj.mjtObj.mjOBJ_EQUALITY, "human_grasp_cover")
    b.data.eq_active[grip] = True
    assert not is_human_parked(b)
