"""Shared-clock human task controller native-physics verification."""
import numpy as np
import pytest
from hrc_studio.human.execution import HumanTaskController
from hrc_studio.human.motion import HumanMotion, human_workcell_backend
from hrc_studio.task.graph import assembly_graph
from hrc_studio.task.verification import verify_placements


def test_shared_motion_requests_one_native_tick_and_never_steps_itself():
    backend = human_workcell_backend()
    h = HumanMotion(backend)
    path = h.iter_move_to([.08,-.59,.683],shared_clock=True)
    count = 0
    while True:
        before=backend.tick
        try:
            assert next(path) is None
        except StopIteration as done:
            assert done.value.success
            assert done.value.ticks==count
            break
        assert backend.tick==before
        backend.step()
        count+=1
    assert count>=10
    assert np.allclose(h.wrist,[.08,-.59,.683])
    assert backend.tick==count


def test_human_controller_refuses_clock_errors_and_retains_grip_on_cancel():
    backend=human_workcell_backend()
    with pytest.raises(ValueError,match="No tested human execution recipe"):
        HumanTaskController(backend,"A5")
    c=HumanTaskController(backend,"A1")
    assert c.prepare_tick()
    assert backend.tick==0
    with pytest.raises(RuntimeError,match="finish_tick"):
        c.prepare_tick()
    assert c.finish_tick().state=="failed"
    assert c.status.terminal
    backend.reset()
    c=HumanTaskController(backend,"A1")
    backend.step()
    assert not c.prepare_tick()
    assert "outside" in c.status.reason
    # Validate cancellation does not manipulate physical grip constraints.
    backend.reset()
    h=HumanMotion(backend)
    c=HumanTaskController(backend,"A1",h)
    idx=h._grips["base"]
    backend.data.eq_active[idx]=True # test fixture only; not an awarded task
    before=backend.data.qpos.copy()
    assert c.cancel().state=="cancelled"
    assert c.held_parts==("base",)
    assert np.array_equal(before,backend.data.qpos)
    assert backend.tick==0
    assert not c.prepare_tick()


@pytest.mark.parametrize("tasks",[("A1","A3","A4"),("A1","A4","A3")])
def test_native_cooperative_human_assembly_subset(tasks):
    backend=human_workcell_backend()
    h=HumanMotion(backend)
    graph=assembly_graph()
    for task in tasks:
        ctrl=HumanTaskController(backend,task,h)
        begin=backend.tick
        while ctrl.prepare_tick():
            before=backend.tick
            backend.step()
            assert backend.tick==before+1
            ctrl.finish_tick()
            assert backend.tick-before==1
        assert ctrl.status.state=="completed",ctrl.status
        assert backend.tick>begin
        assert not ctrl.held_parts
        check=verify_placements(graph.by_id[task].completion,backend.snapshot(),held_parts=frozenset())
        assert check.passed,check.reasons





def test_fixed_stance_refuses_unreachable_nominal_parts():
    backend=human_workcell_backend()
    h=HumanMotion(backend)
    for part in ("cover","insert_1","insert_2","tab_1","tab_2"):
        result=h.solve(h.grasp_target(part),collision_check=False)
        assert not result.success
        assert result.reason=="reach_or_joint_limits"
