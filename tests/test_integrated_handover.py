"""Scheduler-level acceptance for the opt-in fixture-mediated transfer."""
from dataclasses import replace
from pathlib import Path
import numpy as np
import mujoco as mj
import pytest
from hrc_studio.collaboration import CollaborationSession
from hrc_studio.config import ConfigError, load_config, parse_config
from hrc_studio.task.coordinator import TaskCoordinator, TaskConflict, TaskStatus
from hrc_studio.task.graph import BASE, LEFT, TaskGraph, assembly_graph
from hrc_studio.task.handover import STAGED_LEFT
from hrc_studio.task.verification import verify_placements

CONFIG=Path(__file__).resolve().parents[1]/'configs/assembly_collaboration_handover.json'


def _fixture():
    """A3-only test fixture: position A1 at its destination at reset, no A1 credit."""
    s=CollaborationSession(load_config(CONFIG))
    b=s.backend
    addr=int(b.model.jnt_qposadr[b.model.joint('base_free').id])
    b.data.qpos[addr:addr+7]=np.r_[b.data.xpos[b.model.body(BASE.reference).id]+BASE.offset_m,BASE.rotation_wxyz]
    mj.mj_forward(b.model,b.data)
    task=replace(s.graph.by_id['A3'],dependencies=())
    s.coordinator=TaskCoordinator(TaskGraph((task,)),validated_capabilities=(('A3','robot'),),max_attempts=2,
                                  episode_limit_ns=s.config.max_steps*b.dt_ns)
    return s


def _advance(s,condition,max_ticks):
    end=s.tick+max_ticks
    while not condition():
        assert not s.finished,s.completion_reason
        assert s.tick<end,(s.tick,s.record()['collaboration'])
        s._tick()


def test_configuration_and_legacy_mask():
    s=CollaborationSession(load_config(CONFIG))
    assert s.layout_asset=='assembly_handover_v1.xml'
    assert s.graph.by_id['A3'].required_agents==('human','robot')
    assert ('A3','robot') in s.capabilities and ('A3','human') not in s.capabilities
    assert not assembly_graph().by_id['A3'].required_agents
    raw=s.config.to_dict(); raw['scene']['parameters']['parallel']=True
    with pytest.raises(ConfigError,match='staged handover requires guarded'):
        CollaborationSession(parse_config(raw))


def test_atomic_dual_agent_reservation_failure_and_expiration():
    s=_fixture(); b=s.backend; b.step(300)
    # Native physical fixture with A3 no dependencies. Neither executor may be
    # admitted if the donor is unavailable. Both owners are reserved together.
    c=s.coordinator
    with pytest.raises(TaskConflict,match='required participant'):
        c.dispatch('A3','robot',b.snapshot(),held_parts=(),available_agents=('robot',))
    assert not c.reservations and not c.active_agents
    a=c.dispatch('A3','robot',b.snapshot(),held_parts=())
    assert dict(c.active_agents)=={'human':a.id,'robot':a.id}
    assert set(c.reservations)=={'base_jig','left_block','transfer_pad','exclusive_handover'}
    assert {o.active_task for o in s._observe().agents}=={'A3'}
    assert all(o.busy for o in s._observe().agents)
    c.fail(a.id,b.snapshot(),'fixture test fail')
    for held,safe in ((('left_block',),True),((),False)):
        with pytest.raises(TaskConflict,match='unsafe recovery'):
            c.confirm_safe_release(a.id,b.snapshot(),held_parts=held,controllers_safe=safe)
    assert dict(c.active_agents)=={'human':a.id,'robot':a.id}
    c.confirm_safe_release(a.id,b.snapshot(),held_parts=(),controllers_safe=True)
    assert not c.active_agents and not c.reservations and c.statuses['A3']==TaskStatus.PENDING
    # Two owners of the same attempt must never duplicate deadline failure.
    c2=TaskCoordinator(c.graph,validated_capabilities=(('A3','robot'),),episode_limit_ns=(b.tick+1)*b.dt_ns)
    a2=c2.dispatch('A3','robot',b.snapshot(),held_parts=())
    b.step(); c2.expire(b.snapshot())
    assert sum(e.kind=='recovery_required' for e in c2.events)==1
    assert dict(c2.active_agents)=={'human':a2.id,'robot':a2.id}


def test_native_support_dwell_stop_and_retry_dual_locks():
    s=_fixture()
    def transfer():
        info=s.active.get('robot',{})
        return info.get('controller') if info.get('attempt') and info['attempt'].task_id=='A3' else None
    _advance(s,lambda: transfer() is not None and transfer().phase=='support_dwell',25000)
    first=transfer(); aid=s.active['robot']['attempt'].id
    assert verify_placements((BASE,STAGED_LEFT),s.backend.snapshot(),held_parts=s._held()).passed
    assert dict(s.coordinator.active_agents)=={'human':aid,'robot':aid}
    assert set(s.record()['collaboration']['active'])=={'human','robot'}
    assert all(o.busy and o.active_task=='A3' for o in s._observe().agents)
    stop_tick=s.tick
    s.safety.request_stop('fixture test support dwell interruption')
    s._tick()
    assert first.state=='cancelled' and not first.held_parts
    assert s.coordinator.statuses['A3']==TaskStatus.RECOVERING
    assert dict(s.coordinator.active_agents)=={'human':aid,'robot':aid}
    s.advance(40)
    assert dict(s.coordinator.active_agents)=={'human':aid,'robot':aid}
    s.safety.clear_external_stop()
    _advance(s,lambda: transfer() is not None and transfer() is not first,1000)
    second=transfer(); aid2=s.active['robot']['attempt'].id
    assert aid2=='A3:2' and second.phase=='support_dwell'
    assert 'Retry from measured staging pad' in second.events[0].reason
    assert dict(s.coordinator.active_agents)=={'human':aid2,'robot':aid2}
    _advance(s,lambda: s.coordinator.statuses['A3']==TaskStatus.SUCCEEDED,25000)
    assert not s.coordinator.reservations and not s.coordinator.active_agents
    assert not s._held() and s.overlap_ticks==0
    assert verify_placements((BASE,LEFT),s.backend.snapshot(),held_parts=s._held()).passed
    assert [o['success'] for o in s.outcomes]==[False,True]
    assert sum(e.kind=='protective_stop' and e.tick==stop_tick for e in s.safety.events)==1
    assert second.robot_result.max_lift_m>=.06
    assert next(e.tick for e in second.events if 'Recipient authorized' in e.reason)-second.events[0].tick>=250
    assert next(e.tick for e in s.coordinator.events if e.kind=='verified_success')-next(e.tick for e in s.coordinator.events if e.kind=='execution_done')>=250
