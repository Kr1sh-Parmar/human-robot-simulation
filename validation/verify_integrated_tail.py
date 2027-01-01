"""Native integrated A1/A2 checkpoint; does not claim end-to-end assembly."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import mujoco as mj
from hrc_studio.collaboration import CollaborationSession
from hrc_studio.config import load_config
from verify_collaboration import source_fingerprint

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    if a.output.exists(): p.error("choose a new output")
    root=Path(__file__).resolve().parents[1]
    before=source_fingerprint(); start=perf_counter()
    session=CollaborationSession(load_config(root/'configs/assembly_collaboration_tail_overlap.json'))
    d=session.backend.data; m=session.backend.model
    wrist=mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,'human_hand')
    actual=0
    while not session.finished and session.tick < 25000:
        q=d.qpos[:7].copy(); h=d.xpos[wrist].copy()
        n=session.overlap_ticks
        session._tick()  # trusted validator samples a single authoritative tick
        if session.overlap_ticks>n and np.linalg.norm(d.qpos[:7]-q)>1e-7 and np.linalg.norm(d.xpos[wrist]-h)>1e-7: actual+=1
        if all(session.coordinator.statuses[x].value=='succeeded' for x in ('A1','A2')): break
    report=session.research_record(); report['checkpoint_only']=True
    report['actual_simultaneous_displacement_ticks']=actual
    report['source_unchanged']=before==source_fingerprint()
    report['wall_s']=perf_counter()-start
    state=report['final']['collaboration']
    report['checkpoint_acceptance']=(all(state['tasks'][x]=='succeeded' for x in ('A1','A2')) and
        state['overlap_ticks']>0 and actual>0 and not state['reservations'] and not session.safety.events and
        not state['assembly_complete'] and report['source_unchanged'])
    with a.output.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2,allow_nan=False)
    print('checkpoint:',report['checkpoint_acceptance'],'tick',session.tick,'overlap',state['overlap_ticks'],'actual',actual,'clearance',state['minimum_clearance_m'],'wall',report['wall_s'],flush=True)
    raise SystemExit(0 if report['checkpoint_acceptance'] else 1)
