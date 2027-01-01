"""Actual A7 three-transfer integration with independent task-gate acknowledgement."""
from dataclasses import replace
from pathlib import Path
import math
import mujoco
import numpy as np
import pytest

from hrc_studio.physics import MujocoBackend
from hrc_studio.robot.execution import robot_task_controller, final_assembly_spec
from hrc_studio.task.coordinator import TaskCoordinator, TaskConflict, TaskStatus
from hrc_studio.task.graph import assembly_graph, TaskGraph, BASE_PARTS, COVER_STAGE, I1_STAGE, I2_STAGE, I1, I2, FULL_ASSEMBLY
from hrc_studio.task.verification import verify_placements
from hrc_studio.task.safety import SafetySupervisor

SCENE=Path(__file__).resolve().parents[1]/"assets/workcells/assembly_human_v1.xml"


def backend():
    return MujocoBackend.from_xml_path(SCENE, reset_keyframe="panda_home")


def pre_seated():
    """Only initial test fixture setup; subsequent transfers entirely native."""
    b=backend()
    for t in (*BASE_PARTS,COVER_STAGE,I1_STAGE,I2_STAGE):
        ref=b.data.xpos[b.model.body(t.reference).id].copy()
        addr=b.model.jnt_qposadr[b.model.joint(t.part+'_free').id]
        b.data.qpos[addr:addr+7]=np.r_[ref+np.asarray(t.offset_m),t.rotation_wxyz]
        mujoco.mj_forward(b.model,b.data)
    b.step(300)
    assert verify_placements((*BASE_PARTS,COVER_STAGE,I1_STAGE,I2_STAGE),b.snapshot(),held_parts=()).passed
    return b


def actual_a7_coordinator(b):
    # Isolated A7 retains the real full graph task predicates/locks, but removes
    # prior dependency execution to allow the pre-seated diagnostic fixture.
    task=replace(assembly_graph().by_id['A7'],dependencies=())
    c=TaskCoordinator(TaskGraph((task,)),validated_capabilities=(("A7","robot"),))
    a=c.dispatch('A7','robot',b.snapshot(),held_parts=())
    return c,a


def test_missing_prior_assemblies_fail_closed():
    b=backend()
    c=robot_task_controller(b,'A7')
    assert not c.prepare_tick()
    assert c.status.state=='failed' and 'prerequisite' in c.status.reason
    assert b.tick==0 and not c.held_parts and not c.component_results
    with pytest.raises(RuntimeError):
        c.acknowledge_intermediate(None,snapshot=b.snapshot())
    with pytest.raises(ValueError):
        final_assembly_spec('not-a-part')


def test_native_a7_real_coordinator_dwell_then_cover_and_final_dwell():
    b=pre_seated()
    ledger,a=actual_a7_coordinator(b)
    ctl=robot_task_controller(b,'A7',seed=11,attempt_id=a.id)
    safety=SafetySupervisor(b)
    intermediate_samples=0; first_gate_tick=None; ack_tick=None
    min_sep=.25
    for _ in range(45000):
        if ctl.status.terminal: break
        reading=safety.observe()
        assert reading.permit_motion,reading
        min_sep=min(min_sep,reading.human_robot_distance_m)
        ctl.set_speed_factor(reading.speed_limit_factor)
        before=b.tick
        prepared=ctl.prepare_tick()
        assert b.tick==before
        if not prepared: continue
        b.step(); ctl.finish_tick()
        assert b.tick==before+1
        if ctl.awaiting_intermediate:
            snap=b.snapshot()
            intermediate_samples+=1
            assert len(ctl.component_results)==2
            assert not ctl.held_parts
            assert verify_placements((COVER_STAGE,),snap,held_parts=()).passed
            result=ledger.sample_intermediate(a.id,snap,held_parts=ctl.held_parts)
            if first_gate_tick is None:
                first_gate_tick=b.tick
                with pytest.raises(TaskConflict,match='intermediate'):
                    ledger.mark_execution_done(a.id,snap)
                with pytest.raises(ValueError):
                    ctl.acknowledge_intermediate(result,snapshot=snap)
            if result.completed:
                with pytest.raises(ValueError):
                    ctl.acknowledge_intermediate(replace(result,attempt=replace(a,id='wrong')),snapshot=snap)
                ctl.acknowledge_intermediate(result,snapshot=snap)
                ack_tick=b.tick
                assert not ctl.awaiting_intermediate
    assert ctl.status.state=='completed',ctl.status
    assert intermediate_samples>=251 and ack_tick-first_gate_tick>=250
    assert len(ctl.component_results)==3 and not ctl.held_parts
    assert all(s.state=='completed' and s.max_lift_m>=.06 and s.stable_ticks>=250 for s in ctl.component_results)
    check=verify_placements(FULL_ASSEMBLY,b.snapshot(),held_parts=())
    assert check.passed,check.reasons
    cover_start=next(e.tick for e in ctl.events if e.stage=='cover' and 'Started' in e.reason)
    assert cover_start>=ack_tick
    ledger.mark_execution_done(a.id,b.snapshot())
    for _ in range(251):
        result=ledger.sample(a.id,b.snapshot(),held_parts=())
        if result.completed: break
        b.step()
    assert result.completed and not ledger.reservations and ledger.statuses['A7']==TaskStatus.SUCCEEDED
    assert len([e for e in ledger.events if e.kind=='intermediate_verified'])==1
    print('A7 native done',b.tick,'intermediate',intermediate_samples,'ack',ack_tick,'minsep',min_sep,'components',ctl.component_results,flush=True)


def test_native_a7_cancel_preserves_insert_custody():
    b=pre_seated()
    ctl=robot_task_controller(b,'A7',seed=11)
    safety=SafetySupervisor(b)
    for _ in range(10000):
        if ctl.status.terminal: break
        assert safety.observe().permit_motion
        if ctl.prepare_tick():
            b.step(); ctl.finish_tick()
        if ctl.held_parts: break
    assert ctl.status.state=='running' and ctl.held_parts==('insert_1',),ctl.status
    before=b.tick
    assert ctl.cancel().state=='cancelled' and ctl.held_parts==('insert_1',)
    assert not ctl.prepare_tick() and not ctl.awaiting_intermediate and b.tick==before
