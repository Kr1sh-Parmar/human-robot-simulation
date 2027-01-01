"""Read-only playback of verified native matched-experiment pose records.

No policies, controller, integration step or interpolation are used. The complete
state hash is validated at the terminal record; old pose samples have only the
trial envelope checksum. New pose samples also carry an independent checksum
and complete mocap pose. Geometry and contact counts are checked against the
recorded endpoint, not inferred as new physical outcomes.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import csv
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from .export import verified_trials
from .matched import ROOT, digest, read

GROUPS=('task_events','workspace_events','intrusion_events','safety_events','scenario_events')


def _hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _number(value):
    return type(value) in (float,int) and math.isfinite(value)


def _sha(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def _array(value,shape,label):
    a=np.asarray(value,dtype=float)
    if a.shape!=shape or not np.isfinite(a).all():
        raise ValueError(f'invalid recorded {label}: expected finite array {shape}')
    return a


def _terminal_hash(final):
    copy={k:v for k,v in final.items() if k!='state_sha256'}
    return hashlib.sha256(json.dumps(copy,sort_keys=True,separators=(',',':'),
                                         allow_nan=False).encode('utf-8')).hexdigest()


@dataclass
class ReplayTrial:
    trial_id: str
    condition: str
    seed: int
    config: dict
    frames: tuple
    events: tuple
    metrics: dict
    source_sha256: str
    asset: str
    has_native_pose: bool

    def __post_init__(self):
        self.ticks=tuple(f['tick'] for f in self.frames)
        self.event_ticks=tuple(e['tick'] for e in self.events)

    def at_or_before(self,tick):
        """Use the original sampled frame, never interpolate missing poses."""
        if not self.frames:
            raise ValueError('trial has no physical trajectory')
        return self.frames[max(0,bisect_right(self.ticks,tick)-1)]

    def recent_events(self,tick,limit=8):
        end=bisect_right(self.event_ticks,tick)
        return self.events[max(0,end-limit):end]

    def events_between(self,start,end):
        """Actual event ticks (start exclusive, end inclusive)."""
        return self.events[bisect_right(self.event_ticks,start):bisect_right(self.event_ticks,end)]


def _parse_trial(trial,payload,sha):
    trace=payload['trace']; final=trace['final']; frames=trace.get('offline_physical_trajectory',[])
    if not frames:
        return None
    if final.get('state_sha256')!=_terminal_hash(final):
        raise ValueError('terminal state checksum mismatch')
    terminal=final['tick']; interval=trace['trajectory_interval_ticks']
    if type(terminal) is not int or terminal<0 or type(interval) is not int or interval<1:
        raise ValueError('invalid trajectory interval or terminal tick')
    expected=list(range(0,terminal,interval))+[terminal]
    if [f['tick'] for f in frames]!=expected:
        raise ValueError('trajectory frame timing does not match declared sample cadence')
    dt=trial['config']['physics']['timestep_ns']/1e9
    asset=final['collaboration']['layout_asset']
    native=('replay_schema_version' in frames[0])
    nq=len(final['qpos']); nv=len(final['qvel']); nb=len(final['body_positions'])
    for f in frames:
        if type(f['tick']) is not int or not _number(f['time_s']) or not math.isclose(f['time_s'],f['tick']*dt,abs_tol=1e-9,rel_tol=0):
            raise ValueError('trajectory time mismatch')
        if not _sha(f['state_sha256']) or type(f['contacts']) is not int or f['contacts']<0:
            raise ValueError('invalid state hash or contact count')
        for name,shape in [('qpos',(nq,)),('qvel',(nv,)),('body_positions',(nb,3))]:
            _array(f[name],shape,name)
        if ((f['minimum_clearance_m'] is not None and not _number(f['minimum_clearance_m']))
                or not isinstance(f['tasks'],dict) or not isinstance(f['active'],dict)):
            raise ValueError('invalid recorded task or clearance fields')
        if ('replay_schema_version' in f)!=native:
            raise ValueError('mixed legacy and native trajectory frame schemas')
        if native:
            if (f['replay_schema_version']!=1 or f['layout_asset']!=asset
                    or f['replay_sha256']!=digest({k:v for k,v in f.items() if k!='replay_sha256'})):
                raise ValueError('replay frame checksum or schema mismatch')
            if not _number(f['physics_time_s']) or not math.isclose(f['physics_time_s'],f['time_s'],abs_tol=1e-8,rel_tol=0):
                raise ValueError('recorded engine clock mismatch')
    for key in ('tick','time_s','qpos','qvel','body_positions','state_sha256','contacts'):
        if frames[-1][key]!=final[key]:
            raise ValueError(f'replay terminal {key} mismatch')
    for key in ('leader','tasks','active','minimum_clearance_m'):
        if frames[-1][key]!=final['collaboration'][key]:
            raise ValueError(f'replay terminal {key} mismatch')
    events=[]
    for group in GROUPS:
        for event in trace.get(group,[]):
            events.append({'tick':event['tick'],'group':group,'detail':event})
    for arbitration in trace.get('decision_trace',[]):
        d=arbitration['decision']
        events.append({'tick':d['tick'],'group':'decision','detail':d})
    for outcome in trace.get('outcome_trace',[]):
        events.append({'tick':outcome['completed_tick'],'group':'outcome','detail':outcome})
    if any(type(e['tick']) is not int or not 0<=e['tick']<=terminal for e in events):
        raise ValueError('event tick outside recorded episode')
    events.sort(key=lambda e:e['tick'])
    return ReplayTrial(trial['id'],trial['condition'],trial['seed'],trial['config'],
                       tuple(frames),tuple(events),payload['metrics'],sha,asset,native)


@dataclass
class ReplayRun:
    directory: Path
    manifest_sha256: str
    manifest: dict
    trials: tuple
    unrecorded: tuple

    def same_seed_peers(self,trial):
        return tuple(t for t in self.trials if t.seed==trial.seed and t.trial_id!=trial.trial_id)

    def open_pose(self,trial):
        if not trial.has_native_pose:
            raise ValueError('Legacy recording has no exact mocap quaternions; 3D pose playback unavailable')
        prov=self.manifest['provenance']
        if prov['mujoco']!=mujoco.__version__:
            raise ValueError('MuJoCo version differs from the recorded trial')
        # Replay compiles only the checked original XML/mesh assets and does
        # not load frozen experiment Python or user model plugins.
        files=prov['files']
        rel='assets/workcells/'+trial.asset
        if Path(trial.asset).name!=trial.asset or rel not in files or not rel.endswith('.xml'):
            raise ValueError('invalid or unrecorded replay layout asset')
        for name,value in files.items():
            if name.startswith('assets/'):
                path=(ROOT/name).resolve()
                if not path.is_relative_to(ROOT/'assets') or not path.is_file() or _hash_file(path)!=value:
                    raise ValueError(f'recorded asset checksum mismatch: {name}')
        return PoseReader(ROOT/rel,trial.frames[0])


def load_replay(directory):
    directory=Path(directory).resolve()
    manifest_hash,data=verified_trials(directory)
    manifest=read(directory/'manifest.json')
    if digest(manifest)!=manifest_hash:
        raise RuntimeError('run manifest changed during replay load')
    trials=[]; unrecorded=[]
    for trial,payload,sha in data:
        if payload and payload.get('status')=='executed':
            replay=_parse_trial(trial,payload,sha)
            if replay is not None:
                trials.append(replay)
                continue
        unrecorded.append(trial['id'])
    if not trials:
        raise ValueError('No executed trials with recorded trajectory. Set trajectory_interval_ticks in the experiment design.')
    return ReplayRun(directory,manifest_hash,manifest,tuple(trials),tuple(unrecorded))


class PoseReader:
    """Independent display-only MjData, no live session or physics advance API."""
    def __init__(self,path,first):
        self.model=mujoco.MjModel.from_xml_path(str(path))
        self.data=mujoco.MjData(self.model)
        self.backend=SimpleNamespace(model=self.model,data=self.data)
        self.apply(first)

    def apply(self,f):
        m,d=self.model,self.data
        for dest,key in [(d.qpos,'qpos'),(d.qvel,'qvel'),(d.mocap_pos,'mocap_pos'),
                         (d.mocap_quat,'mocap_quat')]:
            dest[:]=_array(f[key],dest.shape,key)
        eq=np.asarray(f['equality_active'])
        if eq.shape!=d.eq_active.shape or not np.isin(eq,[0,1]).all():
            raise ValueError('invalid recorded equality state')
        d.eq_active[:]=eq
        d.time=f['physics_time_s']
        # Derive display transforms from the stored state. No integration,
        # no inferred pressure/force data, and no control dispatch.
        mujoco.mj_forward(m,d)
        pos=_array(f['body_positions'],d.xpos.shape,'body_positions')
        quat=_array(f['body_quaternions'],d.xquat.shape,'body_quaternions')
        err=float(np.max(np.abs(d.xpos-pos)))
        # q and -q represent the same rotation.
        orientation_error=float(np.max(np.minimum(np.max(np.abs(d.xquat-quat),axis=1),
                                                  np.max(np.abs(d.xquat+quat),axis=1))))
        if (err>1e-8 or orientation_error>1e-8 or int(d.ncon)!=f['contacts']
                or not np.array_equal(d.qpos,np.asarray(f['qpos']))
                or not np.array_equal(d.qvel,np.asarray(f['qvel']))):
            raise ValueError(f'recorded pose/geometry/contact mismatch (position {err:.3g} m, rotation {orientation_error:.3g})')
        self.last_tick=f['tick']
        return err,orientation_error


def comparison_rows(primary,peer=None):
    if peer is not None and primary.seed!=peer.seed:
        raise ValueError('paired comparison requires the same simulation seed')
    series=[primary] if peer is None else [primary,peer]
    return [{'trial_id':t.trial_id,'seed':t.seed,'tick':f['tick'],'time_s':f['time_s'],
             'completed_tasks':sum(v=='succeeded' for v in f['tasks'].values()),
             'minimum_clearance_so_far_m':f['minimum_clearance_m'],'leader':f['leader'],
             'recorded_contacts':f['contacts'],'state_sha256':f['state_sha256']}
            for t in series for f in t.frames]


def export_comparison(path,primary,peer=None):
    rows=comparison_rows(primary,peer)
    with Path(path).open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    return len(rows)
