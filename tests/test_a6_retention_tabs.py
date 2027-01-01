"""Native shared-clock A6 acceptance on the reachable tab layout.

Fixture-only setup seats the earlier assemblies before execution. From the
settled fixture onward the tab transfer, parking, and stability dwell advance
through real MuJoCo steps; no pose assignment grants A6 credit.
"""
from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np

from hrc_studio.human.execution import HumanTaskController
from hrc_studio.human.motion import HumanMotion
from hrc_studio.physics import MujocoBackend
from hrc_studio.robot.parking import RobotParkingController, is_robot_parked
from hrc_studio.task.coordinator import TaskCoordinator, TaskStatus
from hrc_studio.task.graph import (BASE, LEFT, RIGHT, TAB1, TAB2, COVER_STAGE,
                                   I1_STAGE, I2_STAGE, TaskGraph, assembly_graph)
from hrc_studio.task.safety import SafetySupervisor
from hrc_studio.task.verification import verify_placements
from hrc_studio.task.workspace import is_human_parked


ASSETS=Path(__file__).resolve().parents[1]/"assets/workcells"
PRESEATED=(BASE,LEFT,RIGHT,COVER_STAGE,I1_STAGE,I2_STAGE)


def _backend(version=2, *, already_seated=()):
    b=MujocoBackend.from_xml_path(ASSETS/f"assembly_human_v{version}.xml",
                                  reset_keyframe="panda_home")
    for target in (*PRESEATED,*already_seated):
        ref=b.data.xpos[b.model.body(target.reference).id].copy()
        addr=int(b.model.jnt_qposadr[b.model.joint(target.part+"_free").id])
        b.data.qpos[addr:addr+7]=np.r_[ref+np.asarray(target.offset_m),target.rotation_wxyz]
        mj.mj_forward(b.model,b.data)
    b.step(300)
    assert verify_placements((*PRESEATED,*already_seated),b.snapshot(),held_parts=()).passed
    return b


def test_v1_a6_refuses_unreachable_sources_without_step_or_grasp():
    b=_backend(version=1)
    h=HumanMotion(b)
    qpos=b.data.qpos.copy(); mocap=b.data.mocap_pos.copy(); tick=b.tick
    c=HumanTaskController(b,"A6",h)
    assert not c.prepare_tick()
    assert c.status.state=="failed" and "source outside human reach" in c.status.reason
    assert b.tick==tick and not c.held_parts
    assert np.array_equal(qpos,b.data.qpos) and np.array_equal(mocap,b.data.mocap_pos)


def _run_native_a6(already_seated=()):
    b=_backend(already_seated=already_seated)
    park=RobotParkingController(b,seed=42)
    while not park.status.terminal:
        before=b.tick
        if park.prepare_tick():
            assert b.tick==before
            b.step(); park.finish_tick()
        assert b.tick<=3000
    assert park.status.state=="completed",park.status
    assert is_robot_parked(b) and is_human_parked(b)
    h=HumanMotion(b)
    task=replace(assembly_graph().by_id["A6"],dependencies=())
    ledger=TaskCoordinator(TaskGraph((task,)),validated_capabilities=(("A6","human"),))
    attempt=ledger.dispatch("A6","human",b.snapshot(),held_parts=())
    c=HumanTaskController(b,"A6",h)
    safety=SafetySupervisor(b)
    min_sep=.25; start=b.tick; grasped=set(); checks=0
    initial_positions={t.part:b.data.xpos[b.model.body(t.part).id].copy() for t in (TAB1,TAB2)}
    while not c.status.terminal:
        reading=safety.observe()
        assert reading.permit_motion,reading
        min_sep=min(min_sep,reading.human_robot_distance_m)
        h.set_speed_factor(reading.speed_limit_factor)
        before=b.tick
        prepared=c.prepare_tick()
        assert b.tick==before
        grasped.update(c.held_parts)
        if prepared:
            # Same pre-step kinematic refresh and protective check as session.
            preflight=safety.observe(refresh_kinematics=True)
            assert preflight.permit_motion,preflight
            min_sep=min(min_sep,preflight.human_robot_distance_m)
            b.step(); c.finish_tick()
            reading=safety.observe()
            assert reading.permit_motion,reading
            min_sep=min(min_sep,reading.human_robot_distance_m)
            checks+=1
            assert b.tick==before+1
        assert b.tick-start<=25000
    assert c.status.state=="completed",c.status
    assert not c.held_parts and is_human_parked(b) and is_robot_parked(b)
    expected_grasps={TAB1.part,TAB2.part}-{t.part for t in already_seated}
    assert grasped==expected_grasps
    for part in expected_grasps:
        assert np.linalg.norm(b.data.xpos[b.model.body(part).id]-initial_positions[part])>.10
    check=verify_placements((*PRESEATED,TAB1,TAB2),b.snapshot(),held_parts=())
    assert check.passed,check.reasons
    assert ledger.reservations
    ledger.mark_execution_done(attempt.id,b.snapshot())
    dwell_start=b.tick
    for _ in range(251):
        result=ledger.sample(attempt.id,b.snapshot(),held_parts=())
        if result.completed: break
        b.step()
    assert result.completed and not ledger.reservations
    assert ledger.statuses["A6"]==TaskStatus.SUCCEEDED
    assert b.tick-dwell_start==250
    assert min_sep>=.20
    print(f"A6 native fixture seed42: start={start} ticks={checks} final={b.tick} "
          f"park={park.status.strategy} min_clearance={min_sep:.9f} "
          f"dwell={b.tick-dwell_start} grasped={sorted(grasped)}",flush=True)


def test_v2_native_a6_both_tabs_and_coordinator_dwell():
    _run_native_a6()


def test_v2_native_a6_retry_skips_verified_seated_tab():
    _run_native_a6(already_seated=(TAB1,))
