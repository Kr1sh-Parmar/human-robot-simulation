"""Native A8 synthetic geometric/contact inspection and authoritative clock checks."""
from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from hrc_studio.human.inspection import HumanInspectionController, inspect_parts
from hrc_studio.physics import MujocoBackend
from hrc_studio.robot.parking import RobotParkingController, is_robot_parked
from hrc_studio.task.coordinator import TaskCoordinator, TaskConflict, TaskStatus
from hrc_studio.task.graph import FULL_ASSEMBLY, TaskGraph, assembly_graph
from hrc_studio.task.safety import SafetySupervisor
from hrc_studio.task.verification import verify_placements
from hrc_studio.task.workspace import is_human_parked

SCENE = Path(__file__).resolve().parents[1] / "assets/workcells/assembly_human_v2.xml"


def pre_seated(*, omit=()):
    """Prepare only the initial fixture; test no upstream task execution credit."""
    b = MujocoBackend.from_xml_path(SCENE, reset_keyframe="panda_home")
    for target in FULL_ASSEMBLY:
        if target.part in omit:
            continue
        ref = b.data.xpos[b.model.body(target.reference).id].copy()
        joint = b.model.joint(target.part + "_free").id
        address = b.model.jnt_qposadr[joint]
        b.data.qpos[address:address + 7] = np.r_[ref + np.asarray(target.offset_m), target.rotation_wxyz]
        mj.mj_forward(b.model, b.data)
    b.step(500)
    return b


def park(b):
    controller = RobotParkingController(b, seed=42)
    for _ in range(6000):
        if controller.status.terminal:
            break
        before = b.tick
        if controller.prepare_tick():
            assert b.tick == before
            b.step()
            controller.finish_tick()
    assert controller.status.state == "completed", controller.status
    assert is_robot_parked(b)
    assert is_human_parked(b)


def test_native_inspection_stations_and_independent_coordinator_dwell():
    b = pre_seated()
    assert verify_placements(FULL_ASSEMBLY, b.snapshot(), held_parts=()).passed
    park(b)
    task = replace(assembly_graph().by_id["A8"], dependencies=())
    ledger = TaskCoordinator(TaskGraph((task,)), validated_capabilities=(("A8", "human"),))
    attempt = ledger.dispatch("A8", "human", b.snapshot(), held_parts=())
    ctl = HumanInspectionController(b)
    supervisor = SafetySupervisor(b)
    min_sep = .25
    start = b.tick
    for _ in range(22502):
        if ctl.status.terminal:
            break
        assert supervisor.observe().permit_motion
        before = b.tick
        if ctl.prepare_tick():
            assert b.tick == before
            b.step()
            assert b.tick == before + 1
            ctl.finish_tick()
        reading = supervisor.observe()
        assert reading.permit_motion
        min_sep = min(min_sep, reading.human_robot_distance_m)
        assert not ctl.held_parts
    assert ctl.status.state == "completed", ctl.status
    assert ctl.inspection_verified and is_human_parked(b)
    assert b.tick > start
    assert not ctl.prepare_tick()
    observations = ctl.status.observations
    assert [o.station for o in observations] == ["front_left", "front_right", "park_recheck"]
    assert all(o.dwell_ns >= 250_000_000 and o.consecutive_valid_samples >= 126 for o in observations[:2])
    assert observations[0].wrist_m != observations[1].wrist_m
    for observation in observations:
        assert len(observation.parts) == 8
        assert all(p.passed and not p.reasons and p.support_forces_n for p in observation.parts)
        assert all(force > 0. for p in observation.parts for _, force in p.support_forces_n)
    with pytest.raises(TaskConflict, match="inspection"):
        ledger.mark_execution_done(attempt.id, b.snapshot())
    ledger.mark_inspection_done(attempt.id, b.snapshot())
    ledger.mark_execution_done(attempt.id, b.snapshot())
    for _ in range(251):
        result = ledger.sample(attempt.id, b.snapshot(), held_parts=())
        if result.completed:
            break
        b.step()
    assert result.completed and result.settled_ns == 500_000_000
    assert ledger.statuses["A8"] == TaskStatus.SUCCEEDED and not ledger.reservations
    assert verify_placements(FULL_ASSEMBLY, b.snapshot(), held_parts=()).passed
    print("A8 native done", b.tick, "inspection duration ticks", observations[-1].tick-start,
          "minimum separation", min_sep, "station observations", [(o.station, o.tick, o.dwell_ns) for o in observations], flush=True)


def test_inspection_rejects_native_missing_tab():
    b = pre_seated(omit=("tab_2",))
    measurements = {p.part: p for p in inspect_parts(b.snapshot())}
    assert not measurements["tab_2"].passed
    assert measurements["tab_2"].position_error_m > .004
    assert any("position outside target" in reason for reason in measurements["tab_2"].reasons)
    ctl = HumanInspectionController(b)
    tick = b.tick
    assert not ctl.prepare_tick()
    assert ctl.status.state == "failed" and not ctl.inspection_verified
    assert b.tick == tick
    assert ctl.status.observations[0].station == "precondition"
    assert not [p for p in ctl.status.observations[0].parts if p.part == "tab_2"][0].passed


def test_inspection_clock_requires_exactly_one_native_tick():
    b = pre_seated()
    ctl = HumanInspectionController(b)
    with pytest.raises(RuntimeError, match="prepare_tick"):
        ctl.finish_tick()
    assert ctl.prepare_tick()
    with pytest.raises(RuntimeError, match="finish_tick"):
        ctl.prepare_tick()
    b.step(2)
    assert ctl.finish_tick().state == "failed"
    assert "exactly one" in ctl.status.reason and not ctl.inspection_verified
    assert not ctl.prepare_tick()
    ctl = HumanInspectionController(b)
    b.step()
    assert not ctl.prepare_tick()
    assert ctl.status.state == "failed" and "outside inspection controller" in ctl.status.reason


def test_inspection_cancellation_does_not_grant_evidence():
    b = pre_seated()
    ctl = HumanInspectionController(b)
    assert ctl.prepare_tick()
    b.step()
    assert ctl.finish_tick().state == "running"
    tick = b.tick
    ctl.cancel()
    assert ctl.status.state == "cancelled" and not ctl.inspection_verified
    assert not ctl.prepare_tick() and b.tick == tick
