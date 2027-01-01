"""Exploratory A7 constituent sequence with pre-seated prerequisite fixture.

Not a globally enabled A7 controller: A6 must still be executed and the actual
scheduler's intermediate gate acknowledged in the integrated task attempt.
"""
from dataclasses import asdict
from pathlib import Path
import json
import math
import numpy as np
import mujoco
from hrc_studio.physics import MujocoBackend
from hrc_studio.robot.manipulation import PickPlaceController, PickPlaceSpec
from hrc_studio.task.graph import BASE_PARTS, COVER_STAGE, I1_STAGE, I2_STAGE, I1, I2, FULL_ASSEMBLY
from hrc_studio.task.verification import verify_placements
from hrc_studio.task.safety import SafetySupervisor

ROOT=Path(__file__).resolve().parents[1]
b=MujocoBackend.from_xml_path(ROOT/'assets/workcells/assembly_human_v1.xml', reset_keyframe='panda_home')
for t in (*BASE_PARTS,COVER_STAGE,I1_STAGE,I2_STAGE):
    ref=b.data.xpos[b.model.body(t.reference).id].copy()
    addr=b.model.jnt_qposadr[b.model.joint(t.part+'_free').id]
    b.data.qpos[addr:addr+7]=np.r_[ref+np.asarray(t.offset_m),t.rotation_wxyz]
    mujoco.mj_forward(b.model,b.data)
b.step(300)
prereq=verify_placements((*BASE_PARTS,COVER_STAGE,I1_STAGE,I2_STAGE),b.snapshot(),held_parts=frozenset())
assert prereq.passed,prereq
specs=(
    PickPlaceSpec('insert_1','grasp_insert_1','cover_jig','target_insert_1','base',yaw_rad=math.pi/2,
                 pose_tolerance_m=.004,grasp_tcp_z_offset_m=.012,opening_command=160.),
    PickPlaceSpec('insert_2','grasp_insert_2','cover_jig','target_insert_2','base',yaw_rad=math.pi/2,
                 pose_tolerance_m=.004,grasp_tcp_z_offset_m=.012,opening_command=130.),
    PickPlaceSpec('cover','grasp_cover','cover_jig','target_cover_final','base',
                 destination_contact_supports=('left_block','right_block')),
)
post=( (*BASE_PARTS,COVER_STAGE,I1,I2_STAGE), (*BASE_PARTS,COVER_STAGE,I1,I2), FULL_ASSEMBLY )
safety=SafetySupervisor(b)
report={'protocol':'pre-seated physical prerequisite fixture, stationary human, seed11','components':[],
        'prerequisite':asdict(prereq),'intermediate_dwell_ticks':0}
for spec, targets in zip(specs,post):
    c=PickPlaceController(b,spec,seed=11); min_sep=.25
    while not c.status.terminal:
        rd=safety.observe(); min_sep=min(min_sep,rd.human_robot_distance_m)
        if not rd.permit_motion:
            c.cancel(); break
        c.set_speed_factor(rd.speed_limit_factor)
        t=b.tick
        if c.prepare_tick():
            assert b.tick==t
            b.step(); c.finish_tick(); assert b.tick==t+1
    checked=verify_placements(targets,b.snapshot(),held_parts=frozenset(c.held_parts))
    row={'object':spec.object_name,'spec':asdict(spec),'status':asdict(c.status),
         'actual_postcondition':asdict(checked),'separation_lb_m':min_sep, 'events':[asdict(x) for x in c.events]}
    report['components'].append(row); print(row['object'],row['status'],row['actual_postcondition'],flush=True)
    if c.status.state!='completed' or not checked.passed:break
    if spec.object_name=='insert_2':
        # Mirror a conservative continuous 0.5s physical hold in this diagnostic.
        # The integrated coordinator handshake is not exercised here.
        for _ in range(251):
            ck=verify_placements(targets,b.snapshot(),held_parts=frozenset())
            if not ck.passed or not safety.observe().permit_motion:break
            report['intermediate_dwell_ticks']+=1
            b.step()
        if report['intermediate_dwell_ticks']!=251:break
report['full_sequence_pass']=len(report['components'])==3 and all(c['status']['state']=='completed' and c['actual_postcondition']['passed'] for c in report['components']) and report['intermediate_dwell_ticks']==251
(ROOT/'validation/results/robot_a7_sequence_probe_seed11.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print('full sequence pass',report['full_sequence_pass'],flush=True)
