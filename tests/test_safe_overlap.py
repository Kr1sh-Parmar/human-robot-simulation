"""Retreat overlap gate: native geometry, fail-closed admission and route test."""
from dataclasses import replace
from pathlib import Path
import importlib.util

import mujoco as mj
import numpy as np
import pytest

from hrc_studio.human.execution import HumanTaskController
from hrc_studio.human.motion import HumanMotion
from hrc_studio.physics import MujocoBackend
from hrc_studio.robot.parking import RobotParkingController,is_robot_parked
from hrc_studio.task.overlap import admit_a1_a2_tail,retreat_envelope,a1_tail_continuation
from hrc_studio.task.safety import SafetySupervisor

ROOT=Path(__file__).resolve().parents[1]
ASSET=ROOT/'assets/workcells/assembly_human_v2.xml'


def backend():
    return MujocoBackend.from_xml_path(ASSET,reset_keyframe="panda_home")


def test_idle_and_wrong_layout_not_admitted():
    b=backend(); c=HumanTaskController(b,"A1"); r=SafetySupervisor(b).observe()
    opts=dict(layout=ASSET.name,human_controller=c,safety_reading=r,robot_idle=True,held_parts=())
    assert not admit_a1_a2_tail(b,**opts).admitted
    assert "final park segment" in admit_a1_a2_tail(b,**opts).reason
    assert not admit_a1_a2_tail(b,**{**opts,"layout":"assembly_human_v1.xml"}).admitted
    assert not admit_a1_a2_tail(b,**{**opts,"human_controller":HumanTaskController(b,"A3")}).admitted
    c.cancel()
    assert not admit_a1_a2_tail(b,**opts).admitted


def test_retreat_native_whole_arm_not_only_wrist_and_stale_weld():
    b=backend(); h=HumanMotion(b)
    assert not retreat_envelope(b)  # initial wrist too low, not the validated segment
    target=np.array([.08,-.55,1.08+.04*.07/.15])
    pose=h.solve(target,preferred_elbow=[-.22,-.66,1.25],collision_check=False)
    assert pose.success
    h._write_pose(b.data,pose)
    assert not retreat_envelope(b) # stale transforms rejected
    mj.mj_forward(b.model,b.data)
    assert retreat_envelope(b)
    pose=h.solve(target,preferred_elbow=[.08,-.28,1.25],collision_check=False)
    assert pose.success
    h._write_pose(b.data,pose);mj.mj_forward(b.model,b.data)
    assert np.allclose(h.wrist,target) and not retreat_envelope(b)
    h._write_pose(b.data,h.solve(target,preferred_elbow=[-.22,-.66,1.25],collision_check=False))
    mj.mj_forward(b.model,b.data)
    assert retreat_envelope(b)
    b.data.eq_active[b.model.eq("human_grasp_base").id]=True
    assert not retreat_envelope(b)


def test_stage_alone_cannot_relax_custody_or_safety():
    b=backend();c=HumanTaskController(b,"A1"); r=SafetySupervisor(b).observe()
    # A stage-label fixture only; no credit for execution. Actual route is
    # verified in the independent native benchmark below.
    c._stage="park"
    opts=dict(layout=ASSET.name,human_controller=c,safety_reading=r,robot_idle=True,held_parts=())
    assert not admit_a1_a2_tail(b,**{**opts,"held_parts":("base",)}).admitted
    assert not admit_a1_a2_tail(b,**{**opts,"robot_idle":False}).admitted
    for modified in (replace(r,tick=r.tick+1),replace(r,stopped=True),replace(r,human_robot_distance_m=.19)):
        assert not admit_a1_a2_tail(b,**{**opts,"safety_reading":modified}).admitted
    assert not admit_a1_a2_tail(b,**opts).admitted # missing geometry/placement proof
    assert not a1_tail_continuation(b,human_controller=c)


def test_continuation_requires_same_tail_recipe_and_actual_envelope():
    b=backend();h=HumanMotion(b);c=HumanTaskController(b,"A1",h)
    target=np.array([.08,-.55,1.08+.04*.07/.15])
    pose=h.solve(target,preferred_elbow=[-.22,-.66,1.25],collision_check=False)
    assert pose.success
    h._write_pose(b.data,pose);mj.mj_forward(b.model,b.data)
    assert not a1_tail_continuation(b,human_controller=c)
    c._stage="park"
    assert a1_tail_continuation(b,human_controller=c)
    c._stage="settle"
    assert a1_tail_continuation(b,human_controller=c)
    c._stage="carry"
    assert not a1_tail_continuation(b,human_controller=c)
    c._stage="park";c.cancel()
    assert not a1_tail_continuation(b,human_controller=c)


def test_native_model_identity_cannot_be_spoofed_by_filename():
    b=MujocoBackend.from_xml_path(ASSET.parent/'assembly_human_v1.xml',reset_keyframe="panda_home")
    result=admit_a1_a2_tail(b,layout=ASSET.name,human_controller=HumanTaskController(b,"A1"),
                            safety_reading=SafetySupervisor(b).observe(),robot_idle=True,held_parts=())
    assert not result.admitted and "layout" in result.reason


def test_retreat_envelope_cannot_credit_unplaced_base():
    b=backend(); b.step(300)
    parking=RobotParkingController(b,seed=42)
    while not parking.status.terminal:
        if parking.prepare_tick():
            b.step();parking.finish_tick()
        assert b.tick<3000
    assert is_robot_parked(b)
    h=HumanMotion(b); c=HumanTaskController(b,"A1",h);c._stage="park"
    # Geometry-only fixture deliberately leaves the base in its source.
    pose=h.solve([.08,-.55,1.08+.04*.07/.15],preferred_elbow=[-.22,-.66,1.25],collision_check=False)
    assert pose.success
    h._write_pose(b.data,pose);mj.mj_forward(b.model,b.data)
    assert retreat_envelope(b)
    result=admit_a1_a2_tail(b,layout=ASSET.name,human_controller=c,
        safety_reading=SafetySupervisor(b).observe(),robot_idle=True,held_parts=())
    assert not result.admitted and "base not physically released and supported" in result.reason


def test_native_released_base_retreat_and_cover_stage_share_clock():
    spec=importlib.util.spec_from_file_location('verify_safe_overlap',ROOT/'validation/verify_safe_overlap.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    r=module.run(42)
    assert r['accepted'],r['failure']
    assert r['task_statuses']['A1']==r['task_statuses']['A2']=='succeeded'
    assert r['both_actual_motion_ticks']>0 and r['both_substantial_motion_ticks']>0
    assert r['overlap_envelope_ticks']==r['overlap_ticks']>0
    assert r['minimum_clearance_m']>.10 and r['minimum_overlap_clearance_m']>.10
    assert r['final_predicates']['passed'] and not r['reservations']
    assert all(e['kind']!='protective_stop' for e in r['safety_events'])


