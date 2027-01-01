"""Native reference speed limiting on the shared authoritative 2 ms clock."""
from pathlib import Path
import numpy as np
import pytest

from hrc_studio.physics import MujocoBackend
from hrc_studio.robot.motion import JointPlanner, MotionController, VEL
from hrc_studio.human.motion import HumanMotion, human_workcell_backend

SCENE = Path(__file__).resolve().parents[1] / "assets/workcells/assembly_v1.xml"


def _robot_run(schedule):
    b = MujocoBackend.from_xml_path(SCENE, reset_keyframe="panda_home")
    p = JointPlanner(b)
    trajectory = p.plan(p.checker.current_q+np.array([.16,.05,.02,.03,.02,-.02,.02]))
    c = MotionController(b, record_trace=True)
    c.set_speed_factor(schedule(0))
    c.start(trajectory)
    while c.state == "running":
        assert b.tick < 4*trajectory.total_ticks+c.settle_ticks
        tick = b.tick
        f = schedule(tick)
        c.set_speed_factor(f)
        old_progress = c.trajectory_tick
        assert c.prepare_tick()
        assert b.tick == tick
        assert c.trajectory_tick == pytest.approx(min(trajectory.total_ticks,old_progress+f))
        b.step()
        c.finish_tick()
        assert b.tick == tick+1
        sample = c.trace[-1]
        q,v,_ = trajectory.sample_progress(sample.trajectory_tick)
        np.testing.assert_allclose(sample.target_q,q,atol=1e-12,rtol=0)
        np.testing.assert_allclose(sample.target_velocity,v*f,atol=1e-12,rtol=0)
        assert sample.speed_factor == f
        assert np.all(np.abs(sample.actual_velocity) <= VEL+1e-3)
    assert c.state == "completed",c.reason
    assert c.status.rms_error_rad <= .02
    np.testing.assert_allclose(c.checker.current_q,trajectory.goal,atol=.008)
    assert len(c.trace) == b.tick
    assert not c.checker.check_live()
    return b,c,trajectory


def test_robot_half_speed_reference_and_native_execution():
    full,full_controller,t = _robot_run(lambda tick:1.)
    slow,slow_controller,slow_t = _robot_run(lambda tick:.5)
    assert full.tick == t.total_ticks
    assert slow_t == t
    assert slow.tick == 2*full.tick
    assert slow_controller.status.max_speed_rad_s < .6*full_controller.status.max_speed_rad_s


def test_robot_switches_speed_in_flight_without_skipping_physics_ticks():
    b,c,t = _robot_run(lambda tick:1. if tick<75 or tick>=175 else .5)
    assert b.tick == t.total_ticks+50
    assert c.trace[75].trajectory_tick-c.trace[74].trajectory_tick == pytest.approx(.5)
    assert c.trace[175].trajectory_tick-c.trace[174].trajectory_tick == pytest.approx(1.)


def _human_run(schedule):
    b = human_workcell_backend()
    h = HumanMotion(b)
    path = h.iter_move_to([.08,-.59,.71],shared_clock=True)
    update_ticks = h._update_ticks
    cap = h.limits.max_point_speed_mps*update_ticks*b.dt_ns/1e9
    moved_updates = 0
    while True:
        assert b.tick < 2000
        tick=b.tick
        factor = schedule(tick)
        h.set_speed_factor(factor)
        old_elbow,old_wrist=h.elbow,h.wrist
        try:
            assert next(path) is None
        except StopIteration as done:
            assert done.value.success,done.value
            assert done.value.ticks == b.tick
            break
        delta = max(np.linalg.norm(h.elbow-old_elbow), np.linalg.norm(h.wrist-old_wrist))
        assert b.tick == tick
        assert delta <= cap*factor+1e-8
        if delta > 1e-10:
            moved_updates += 1
            assert tick%update_ticks == 0
        b.step()
        assert b.tick == tick+1
    np.testing.assert_allclose(h.wrist,[.08,-.59,.71],atol=1e-8)
    return b.tick,moved_updates


def test_human_half_speed_subdivides_each_pose_update():
    full,count = _human_run(lambda tick:1.)
    slow,slow_count = _human_run(lambda tick:.5)
    assert slow == 2*full
    assert slow_count == 2*count


def test_human_switches_speed_between_updates():
    full,_ = _human_run(lambda tick:1.)
    changed,_ = _human_run(lambda tick:.5 if 17<=tick<60 else 1.)
    assert changed > full  # smaller subsequent samples, not a skipped kernel tick


def test_speed_factor_validation_and_atomicity():
    b = human_workcell_backend()
    h = HumanMotion(b)
    c = MotionController(b)
    for bad in (0, -1, 1.1, float('nan'), float('inf'), True):
        with pytest.raises(ValueError,match="Speed factor"):
            h.set_speed_factor(bad)
        with pytest.raises(ValueError,match="Speed factor"):
            c.set_speed_factor(bad)
    c.start(JointPlanner(b).plan(c.checker.current_q+[.04,0,0,0,0,0,0]))
    assert c.prepare_tick()
    with pytest.raises(RuntimeError,match="prepared tick"):
        c.set_speed_factor(.5)
    assert b.tick==0
    c.cancel()
    assert c.state=="cancelled" and b.tick==0
