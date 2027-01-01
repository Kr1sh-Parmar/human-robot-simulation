"""Physical verification of the kinematic human surrogate (native MuJoCo)."""
import math
import mujoco as mj
import numpy as np
from hrc_studio.human import HumanLimits, HumanMotion, human_workcell_backend


def test_reach_joint_limits_and_collision_refusal():
    backend = human_workcell_backend()
    human = HumanMotion(backend)
    pose = human.solve(human.grasp_target("left_block"))
    assert pose.success, pose.reason
    shoulder, elbow, wrist = map(np.array,(pose.shoulder,pose.elbow,pose.wrist))
    assert np.isclose(np.linalg.norm(elbow-shoulder),.32,atol=1e-9)
    assert np.isclose(np.linalg.norm(wrist-elbow),.35,atol=1e-9)
    assert pose.shoulder_elevation_rad <= human.limits.max_shoulder_elevation_rad
    assert pose.elbow_flex_rad <= human.limits.max_elbow_flex_rad
    assert human.solve([3,0,1.1]).reason == "reach_or_joint_limits"
    blocked = [.23,-.30,.87]
    assert human.solve(blocked,collision_check=False).success
    assert not human.solve(blocked).success
    strict = HumanMotion(backend, HumanLimits(max_reach_m=.3))
    assert not strict.solve(human.grasp_target("left_block")).success
    q0=backend.data.qpos.copy()
    assert not human.grasp("left_block").success
    assert not human.held_parts
    assert np.array_equal(q0,backend.data.qpos)
    assert not human.move_to([3,0,1.1]).success
    assert backend.tick == 0


def _body(backend, name):
    return mj.mj_name2id(backend.model,mj.mjtObj.mjOBJ_BODY,name)


def _target(backend, name):
    i=mj.mj_name2id(backend.model,mj.mjtObj.mjOBJ_SITE,name)
    return backend.data.site_xpos[i].copy()


def _stable_on_support(backend, part, expected, support):
    bid=_body(backend,part)
    support_id=_body(backend,support)
    d=backend.data
    # Check all sampled states in a 0.5 s validation window.
    for _ in range(25):
        backend.step(10)
        assert np.linalg.norm(d.xpos[bid]-expected) < .010
        assert abs(d.xquat[bid,0]) > math.cos(math.radians(2.5))
        v=np.empty(6)
        mj.mj_objectVelocity(backend.model,d,mj.mjtObj.mjOBJ_BODY,bid,v,0)
        assert np.linalg.norm(v[3:]) < .02
        assert np.linalg.norm(v[:3]) < .1
        pairs=[]
        for i in range(d.ncon):
            c=d.contact[i]
            pairs.append({int(backend.model.geom_bodyid[c.geom1]),int(backend.model.geom_bodyid[c.geom2])})
        assert {bid,support_id} in pairs


def test_native_a1_a3_physical_placement():
    backend=human_workcell_backend()
    human=HumanMotion(backend)
    peak=0.
    def move(p):
        nonlocal peak
        result=human.move_to(p)
        assert result.success,result
        peak=max(peak,result.peak_update_m)
    def transport(p):
        nonlocal peak
        result=human.transport(p)
        assert result.success,result
        peak=max(peak,result.peak_update_m)
    for p in [[.08,-.59,.90],[.08,-.59,1.08],[.08,-.44,1.15],[-.24,-.18,1.13],human.grasp_target("base")]:
        move(p)
    assert human.grasp("base").success
    assert human.held_parts == ("base",)
    backend.step(25)
    source=backend.data.xpos[_body(backend,"base")].copy()
    transport([-.24,-.18,1.05])
    assert backend.data.xpos[_body(backend,"base"),2] > source[2]+.1
    transport([0.,-.18,1.05])
    target=_target(backend,"target_base")
    transport(target+[0,0,.002])
    assert human.release().success and not human.held_parts
    move([0.,-.18,1.15])
    backend.step(250)
    _stable_on_support(backend,"base",target,"base_jig")
    # A3: actual base-relative target and actual component source.
    move([.2,-.09,1.13]);move(human.grasp_target("left_block"))
    assert human.grasp("left_block").success
    backend.step(25)
    target=_target(backend,"target_left_block")
    for p in [[.2,-.09,1.08],target+[0,0,.14], target+[0,0,.002]]:
        transport(p)
    assert human.release().success and not human.held_parts
    move(target+[0,0,.20])
    backend.step(250)
    _stable_on_support(backend,"left_block",target,"base")
    assert peak <= human.limits.max_point_speed_mps*.02+1e-8


def test_incremental_motion_consumes_real_native_steps_and_reset():
    b=human_workcell_backend();h=HumanMotion(b)
    path=h.iter_move_to([.08,-.59,.71])
    baseline=b.tick
    count=0
    while True:
        try:
            state=next(path)
            count += 1
            assert b.tick > baseline
            assert state.tick == b.tick
            baseline=b.tick
        except StopIteration as done:
            assert done.value.success
            assert done.value.ticks == b.tick
            break
    assert count>1
    assert np.linalg.norm(h.wrist-[.08,-.59,.71])<1e-8
    b.reset()
    assert np.allclose(h.wrist,[.08,-.59,.68])
    assert not h.held_parts
