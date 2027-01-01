"""Validate every recorded replay pose in a settled native matched-run directory."""
import argparse
import json
import hashlib
from pathlib import Path

from hrc_studio.experiments.replay import load_replay, ReplayRun, _parse_trial
from hrc_studio.experiments.matched import read, digest, _load_result, metrics


def load_robustness(source):
    """Validate the independent robustness runner's distinct manifest schema."""
    from run_robustness_holdout import parse_design
    if (source/'.run.lock').exists():
        raise ValueError('robustness run is not settled')
    manifest=read(source/'manifest.json');mh=digest(manifest)
    runner=Path(__file__).with_name('run_robustness_holdout.py')
    if (manifest['runner_sha256']!=hashlib.sha256(runner.read_bytes()).hexdigest()
            or manifest['trials']!=parse_design(manifest['design'])):
        raise ValueError('robustness runner or design identity mismatch')
    trials=[]; unrecorded=[]
    for trial in manifest['trials']:
        path=source/(trial['id']+'.json')
        if not path.exists():unrecorded.append(trial['id']);continue
        p=_load_result(path,trial,mh)
        if p['status']!='executed':unrecorded.append(trial['id']);continue
        if (p['trace']['config_sha256']!=trial['config_sha256']
                or p['trace']['config']!=trial['config'] or p['metrics']!=metrics(p['trace'])):
            raise ValueError('robustness trace identity mismatch')
        replay=_parse_trial(trial,p,hashlib.sha256(path.read_bytes()).hexdigest())
        if replay is None:unrecorded.append(trial['id'])
        else:trials.append(replay)
    if (source/'.run.lock').exists() or digest(read(source/'manifest.json'))!=mh:
        raise ValueError('robustness manifest changed while loading')
    return ReplayRun(source.resolve(),mh,manifest,tuple(trials),tuple(unrecorded))


def verify(source,robustness=False):
    run=load_robustness(source) if robustness else load_replay(source)
    records=[]
    for trial in run.trials:
        row={'trial_id':trial.trial_id,'seed':trial.seed,'source_trial_sha256':trial.source_sha256,
             'frames':len(trial.frames),'events':len(trial.events),'terminal_tick':trial.ticks[-1],
             'exact_native_pose':trial.has_native_pose}
        if trial.has_native_pose:
            pose=run.open_pose(trial)
            errors=[pose.apply(frame) for frame in trial.frames]
            row.update(max_body_position_error_m=max(x[0] for x in errors),
                       max_body_quaternion_component_error=max(x[1] for x in errors),
                       all_recorded_joint_states_and_contact_counts_match=True,
                       mocap_orientation_changed=any(f['mocap_quat']!=trial.frames[0]['mocap_quat'] for f in trial.frames[1:]))
        records.append(row)
    return {'schema_version':1,'source_manifest_sha256':run.manifest_sha256,
            'source_directory':str(run.directory),'trials':records,
            'unrecorded_trials':list(run.unrecorded),'verified_native_samples':
                sum(r['frames'] for r in records if r['exact_native_pose']),
            'verification_mode':'Stored poses with derived MuJoCo geometry, no integration or policy dispatch.'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--robustness',action='store_true',help='Use independent robustness runner manifest schema')
    args=parser.parse_args();report=verify(args.source,args.robustness)
    with args.output.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report,indent=2,allow_nan=False))
