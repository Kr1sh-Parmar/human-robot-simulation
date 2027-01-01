"""Native robot controllers can share one authoritative physics clock."""
from pathlib import Path
import numpy as np
import pytest

from hrc_studio.physics import MujocoBackend
from hrc_studio.robot.motion import JointPlanner, MotionController
from hrc_studio.robot.manipulation import CoverTransfer

SCENE = Path(__file__).resolve().parents[1] / "assets/workcells/assembly_human_v1.xml"

def _backend():
    return MujocoBackend.from_xml_path(SCENE, reset_keyframe="panda_home")

def test_motion_prepare_finish_matches_single_controller_step():
    a, b = _backend(), _backend()
    x, y = MotionController(a), MotionController(b)
    q=x.checker.current_q
    goal=q + np.array([.05, .02, .01, .015, .02, .01, .02])
    x.start(JointPlanner(a).plan(goal))
    y.start(JointPlanner(b).plan(goal))
    with pytest.raises(RuntimeError, match="No motion"):
        y.finish_tick()
    for i in range(30):
        x.step()
        assert y.prepare_tick()
        assert b.tick == i
        with pytest.raises(RuntimeError, match="already prepared"):
            y.prepare_tick()
        b.step()
        y.finish_tick()
        assert a.tick == b.tick
        np.testing.assert_array_equal(a.data.qpos, b.data.qpos)
        np.testing.assert_array_equal(a.data.qvel, b.data.qvel)
    assert x.status == y.status

def test_motion_rejects_wrong_shared_tick_count_and_holds():
    b = _backend()
    c = MotionController(b)
    c.start(JointPlanner(b).plan(c.checker.current_q+np.array([.05,0.,0.,0.,0.,0.,0.])))
    assert c.prepare_tick()
    b.step(2)
    status=c.finish_tick()
    assert status.state == "failed"
    assert "exactly one" in status.reason
    assert c.prepare_tick() is False
    assert b.tick == 2

def test_cover_prepare_finish_matches_standalone_and_cancel():
    a,b = _backend(),_backend()
    x,y=CoverTransfer(a,seed=11),CoverTransfer(b,seed=11)
    with pytest.raises(RuntimeError, match="No manipulation"):
        y.finish_tick()
    for i in range(15):
        x.step()
        assert y.prepare_tick()
        assert b.tick == i
        with pytest.raises(RuntimeError,match="already prepared"):
            y.prepare_tick()
        b.step()
        y.finish_tick()
        assert (a.tick,b.tick)==(i+1,i+1)
        np.testing.assert_array_equal(a.data.qpos,b.data.qpos)
        np.testing.assert_array_equal(a.data.qvel,b.data.qvel)
    assert x.status == y.status
    assert y.prepare_tick()
    assert y.cancel().state == "cancelled"
    assert b.tick == 15
    assert y.prepare_tick() is False
    with pytest.raises(RuntimeError,match="No manipulation"):
        y.finish_tick()

def test_cover_full_shared_tick_transfer_with_stationary_human_geometry():
    b = _backend()
    c=CoverTransfer(b,seed=11)
    assert c.held_parts==()
    saw_grasp=False
    for _ in range(35000):
        if c.status.terminal:
            break
        tick=b.tick
        prepared=c.prepare_tick()
        assert b.tick==tick
        if prepared:
            b.step()
            c.finish_tick()
            assert b.tick==tick+1
            if c.status.stage=="lift":
                assert c.held_parts==("cover",)
                saw_grasp=True
            elif c.status.stage in {"retreat","settle"}:
                assert c.held_parts==()
    result=c.status
    assert result.state=="completed",result
    assert result.stable_ticks>=250
    assert result.placement_error_m<=.010
    assert saw_grasp
    assert c.held_parts==()


def test_cancel_retains_physically_grasped_part():
    b=_backend()
    c=CoverTransfer(b,seed=11)
    while c.status.stage!="lift" and not c.status.terminal:
        c.step()
    assert c.status.stage=="lift",c.status
    assert min(c.status.left_normal_n,c.status.right_normal_n)>=.1
    assert c.held_parts==("cover",)
    assert c.cancel().state=="cancelled"
    assert c.held_parts==("cover",)
