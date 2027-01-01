"""Native staged handover contract tests; fixture-only base setup for unit scope."""
from pathlib import Path
from dataclasses import replace
import numpy as np
import mujoco as mj
from hrc_studio.physics import MujocoBackend
from hrc_studio.robot.parking import RobotParkingController, is_robot_parked
from hrc_studio.task.handover import StagedHandover, STAGED_LEFT
from hrc_studio.task.graph import BASE, LEFT, TaskGraph, assembly_graph
from hrc_studio.task.coordinator import TaskCoordinator, TaskStatus
from hrc_studio.task.verification import verify_placement, verify_placements
from hrc_studio.task.workspace import is_human_parked

ASSET=Path(__file__).resolve().parents[1]/'assets/workcells/assembly_handover_v1.xml'


def _backend(*, seated=True):
    b=MujocoBackend.from_xml_path(ASSET,reset_keyframe='panda_home')
    if seated:
        addr=int(b.model.jnt_qposadr[b.model.joint('base_free').id])
        b.data.qpos[addr:addr+7]=np.r_[b.data.xpos[b.model.body(BASE.reference).id]+BASE.offset_m,BASE.rotation_wxyz]
        mj.mj_forward(b.model,b.data)
    b.step(300)
    park=RobotParkingController(b,seed=42)
    while not park.status.terminal:
        if park.prepare_tick(): b.step(); park.finish_tick()
        assert b.tick<=3000
    assert park.status.state=='completed'
    assert is_robot_parked(b) and is_human_parked(b)
    return b


def _step(b,c):
    tick=b.tick
    if c.prepare_tick():
        assert b.tick==tick
        b.step(); c.finish_tick()
        assert b.tick==tick+1
    else: assert b.tick==tick


def test_unseated_base_refusal_preserves_reservation_and_clock():
    b=_backend(seated=False)
    before=b.tick
    c=StagedHandover(b)
    assert c.terminal and c.state=='failed' and 'base prerequisite' in c.reason
    assert c.reserved and not c.held_parts and b.tick==before


def test_out_of_band_clock_advance_refused():
    b=_backend()
    c=StagedHandover(b)
    assert not c.terminal
    b.step()
    assert not c.prepare_tick() and c.state=='failed'
    assert 'external physics tick' in c.reason and c.reserved


def test_cancel_donor_grip_preserves_physical_weld_and_reservation():
    b=_backend(); c=StagedHandover(b); start=b.tick
    while not c.terminal and not c.held_parts:
        _step(b,c)
        assert b.tick-start<8000
    assert c.held_parts==('left_block',) and c.custody=='human_grasp'
    eq=b.model.equality('human_grasp_left_block').id
    assert b.data.eq_active[eq]
    c.cancel()
    assert c.state=='cancelled' and c.reserved and c.held_parts==('left_block',)
    assert b.data.eq_active[eq]


def test_native_staged_transfer_and_independent_task_dwell():
    b=_backend(); c=StagedHandover(b,seed=42); start=b.tick
    task=replace(assembly_graph().by_id['A3'],dependencies=(),resources=('left_block','base','transfer_pad','exclusive_handover'))
    ledger=TaskCoordinator(TaskGraph((task,)),validated_capabilities=(('A3','robot'),))
    attempt=ledger.dispatch('A3','robot',b.snapshot(),held_parts=())
    # This test reserves A3 under accountable final executor; composite donor
    # execution is internal, not evidence of the general scheduler dispatching both.
    initial=b.data.xpos[b.model.body('left_block').id].copy()
    dwell_samples=0; seen_donor=False; seen_robot=False
    while not c.terminal:
        assert ledger.reservations
        _step(b,c)
        assert b.tick-start<50001
        seen_donor|=c.custody=='human_grasp'
        seen_robot|=c.custody=='robot_grasp'
        if c.phase=='support_dwell':
            assert c.held_parts==() and is_human_parked(b) and is_robot_parked(b)
            assert verify_placement(STAGED_LEFT,b.snapshot(),held_parts=()).passed
            dwell_samples+=1
    assert c.state=='completed',c.reason
    assert seen_donor and seen_robot and dwell_samples>=250
    assert c.custody=='destination_verified' and c.reserved and not c.held_parts
    assert c.min_distance_m>.10
    assert c.robot_result.max_lift_m>=.06
    assert np.linalg.norm(b.data.xpos[b.model.body('left_block').id]-initial)>.20
    assert verify_placements((BASE,LEFT),b.snapshot(),held_parts=()).passed
    ledger.mark_execution_done(attempt.id,b.snapshot()); start_verify=b.tick
    for _ in range(251):
        result=ledger.sample(attempt.id,b.snapshot(),held_parts=())
        if result.completed: break
        b.step()
    assert result.completed and ledger.statuses['A3']==TaskStatus.SUCCEEDED
    assert not ledger.reservations and b.tick-start_verify==250
