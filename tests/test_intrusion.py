"""Bounded environment actor in the actual guarded workcell asset."""
from pathlib import Path
import math

import numpy as np
import pytest

from hrc_studio.physics import MujocoBackend
from hrc_studio.task.intrusion import END_M, MAX_SPEED_MPS, START_M, ObstacleIntrusion
from hrc_studio.task.safety import SafetySupervisor


SCENE=Path(__file__).resolve().parents[1]/"assets/workcells/assembly_human_intrusion_v1.xml"


def backend():
    return MujocoBackend.from_xml_path(SCENE,reset_keyframe="panda_home")


def test_native_bounded_intrusion_triggers_distance_and_resumes_without_contact():
    b=backend()
    fixture=ObstacleIntrusion(b)
    safety=SafetySupervisor(b)
    b.step(300)
    distances=[]
    speeds=[]
    previous=np.array(START_M)
    for _ in range(1230):
        tick=b.tick
        reading=fixture.prepare_tick()
        assert b.tick==tick
        point=np.array(reading.position_m)
        speeds.append(float(np.linalg.norm(point-previous))/(b.dt_ns/1e9))
        previous=point
        result=safety.observe(refresh_kinematics=True)
        distances.append(result.obstacle_distance_m)
        snapshot=b.step()
        assert not any("intrusion_probe" in (c.body_a,c.body_b) for c in snapshot.contacts)
        safety.observe()
    assert b.tick==1530
    assert max(speeds)==pytest.approx(MAX_SPEED_MPS,abs=1e-9)
    assert min(distances)==pytest.approx(.09,abs=1e-6)
    assert fixture.status.position_m==pytest.approx(START_M)
    assert [e.stage for e in fixture.events]==["approach","hold","retreat","complete"]
    assert fixture.events[1].position_m==pytest.approx(END_M)
    stop=[e for e in safety.events if e.kind=="protective_stop"]
    resume=[e for e in safety.events if e.kind=="resume"]
    assert len(stop)==len(resume)==1
    assert stop[0].reason=="obstacle_proximity"
    assert stop[0].obstacle_distance_m>0
    assert resume[0].tick>stop[0].tick
    assert safety.permit_motion
    assert any(e.kind=="speed_reduced" for e in safety.events)


def test_constructor_and_tick_fail_closed():
    b=backend()
    with pytest.raises(ValueError,match="speed bound"):
        ObstacleIntrusion(b,approach_ticks=1)
    fixture=ObstacleIntrusion(b)
    fixture.prepare_tick()
    with pytest.raises(RuntimeError,match="consecutive tick"):
        fixture.prepare_tick()
    b.step(2)
    with pytest.raises(RuntimeError,match="consecutive tick"):
        fixture.prepare_tick()


def test_preflight_retains_pose_when_new_geometry_blocks_path():
    # Add a static collision sphere immediately ahead of the first approach
    # pose in a separate native fixture. No actor is teleported into contact.
    xml='''<mujoco><option timestep=".002" gravity="0 0 0"/>
    <worldbody><body name="intrusion_probe" mocap="true" pos=".32 -1.10 1.17">
    <geom name="intrusion_probe_geometry" type="sphere" size=".05"/></body>
    <body name="blocked_route" pos=".32 -.9901 1.17"><geom type="sphere" size=".05"/></body>
    </worldbody></mujoco>'''
    b=MujocoBackend.from_xml_string(xml)
    fixture=ObstacleIntrusion(b,start_tick=300)
    b.step(300)
    result=fixture.prepare_tick()
    assert result.stage=="blocked"
    assert math.dist(result.position_m,START_M)<1e-12
    assert b.tick==300
    assert np.allclose(b.data.mocap_pos[0],START_M)
    b.step()
    assert fixture.prepare_tick().stage=="blocked"
