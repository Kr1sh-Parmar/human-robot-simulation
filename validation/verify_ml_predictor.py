"""A real native A1 completion followed by a causal ML-assisted next decision."""
import argparse, json
from pathlib import Path
from time import perf_counter
from hrc_studio.config import load_config
from hrc_studio.collaboration import CollaborationSession
from verify_collaboration import source_fingerprint

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('output',type=Path);a=p.parse_args()
    if a.output.exists():p.error('choose a new output')
    root=Path(__file__).resolve().parents[1]; before=source_fingerprint(); started=perf_counter()
    session=CollaborationSession(load_config(root/'configs/assembly_collaboration_ml_predictor.json'))
    found=None
    while not session.finished and session.tick<35000:
        session._tick()
        if session.decisions and session.decisions[-1].get('predictor_evidence',{}).get('applied'):
            found=session.decisions[-1];break
    report=session.research_record(); report['checkpoint_only']=True;report['source_unchanged']=before==source_fingerprint()
    report['wall_s']=perf_counter()-started
    state=report['final']['collaboration']
    report['acceptance']=bool(found and found['predictor_evidence']['successful_human_samples']>=1 and state['tasks']['A1']=='succeeded' and not state['assembly_complete'] and report['source_unchanged'])
    with a.output.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2,allow_nan=False)
    print('accepted',report['acceptance'],'tick',session.tick,'evidence',found.get('predictor_evidence') if found else None,'wall',report['wall_s'],flush=True)
    raise SystemExit(0 if report['acceptance'] else 1)
