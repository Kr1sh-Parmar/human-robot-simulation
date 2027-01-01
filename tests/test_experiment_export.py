import csv, json, hashlib
from pathlib import Path
import pytest
from hrc_studio.experiments.export import export_run, paired_analysis
from hrc_studio.experiments.matched import read, run, atomic_write

BASE=Path(__file__).resolve().parents[1]/'configs/matched_flexible_pilot.json'


def test_native_export_partial_checkpoint_and_integrity(tmp_path):
    raw=read(BASE); raw['base']['physics']['max_steps']=302
    source=tmp_path/'source'; run(raw,source,max_new=1)
    out=tmp_path/'export'; m=export_run(source,out)
    assert m['row_counts']['trials']==2 and not m['private_exported']
    with (out/'trials.csv').open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
    assert [r['status'] for r in rows]==['executed','not_run']
    assert rows[1]['simulated_s']=='' and rows[0]['assembly_complete']=='False'
    assert not (out/'private_worker_trace.json').exists()
    for file,sha in m['files'].items(): assert hashlib.sha256((out/file).read_bytes()).hexdigest()==sha
    assert read(out/'paired_analysis.json')['comparisons'][0]['executed_pairs']==0
    p=next(source.glob('*--*.json')); bad=read(p); bad['payload']['wall_s']=0; atomic_write(p,bad)
    with pytest.raises(RuntimeError,match='integrity mismatch'): export_run(source,tmp_path/'bad')
    assert not (tmp_path/'bad').exists()


def test_paired_differences_exclude_censored_times_and_keep_status():
    data=[]
    def add(c,s,complete=None,t=0):
        p=None if complete is None else {'status':'executed','metrics':{'supported_scope_complete':complete,'simulated_s':t,'protective_stops':0,'authority_transfers':0}}
        data.append(({'condition':c,'seed':s},p,None))
    add('a',1,True,10);add('b',1,True,8)
    add('a',2,True,20);add('b',2,True,23)
    add('a',3,True,30);add('b',3,False,100)
    add('a',4,True,40);add('b',4,None)
    r=paired_analysis(data)['comparisons'][0]
    assert r['planned_pairs']==4 and r['executed_pairs']==3 and r['both_scope_complete_pairs']==2
    assert r['completion_time_delta_s']['mean']==.5
    assert r['scope_completion_delta']['mean']==pytest.approx(-1/3)
    assert r['pairs'][2]['completion_time_delta_s'] is None
    assert r['pairs'][3]['b_status']=='not_run'


def test_native_intrusion_stage_events_export(tmp_path):
    raw=read(BASE);raw['base']['physics']['max_steps']=455
    raw['base']['scene']['parameters']={'workspace_guarded':True,'parallel':False,'physical_intrusion':True}
    source=tmp_path/'source'; result=run(raw,source,max_new=1)
    assert result['rows'][0]['status']=='executed'
    out=tmp_path/'export'; export_run(source,out)
    with (out/'events.csv').open(encoding='utf-8',newline='') as f: events=list(csv.DictReader(f))
    assert any(e['event_group']=='intrusion_events' and e['kind']=='approach' for e in events)


def test_physical_trajectory_sampling_is_explicit_and_separate(tmp_path):
    raw=read(BASE);raw['base']['physics']['max_steps']=302;raw['trajectory_interval_ticks']=100
    source=tmp_path/'source';run(raw,source,max_new=1)
    report=read(next(source.glob('*--*.json')))['payload']['trace']
    samples=report['offline_physical_trajectory']
    assert [x['tick'] for x in samples]==[0,100,200,300,302]
    assert samples[-1]['state_sha256']==report['final']['state_sha256']
    out=tmp_path/'export';m=export_run(source,out)
    assert m['row_counts']['offline_physical_trajectory']==5
    with (out/'offline_physical_trajectory.csv').open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
    assert json.loads(rows[-1]['qpos_json'])==report['final']['qpos']
    assert 'private_worker_record' not in rows[-1]
def test_native_scenario_events_export_and_private_separation(tmp_path):
    raw=read(BASE);raw['base']['physics']['max_steps']=455
    raw['base']['scene']['parameters']={'workspace_guarded':True,'parallel':False,'human_absences':[[0,400]],'robot_grasp_fault':{'tasks':['A2'],'attempts':[1],'probability':1.0}}
    source=tmp_path/'source';run(raw,source,max_new=1)
    out=tmp_path/'public';export_run(source,out)
    with (out/'events.csv').open(encoding='utf-8',newline='') as f: events=list(csv.DictReader(f))
    assert any(e['event_group']=='scenario_events' and e['kind']=='human_unavailable' for e in events)
    assert not (out/'private_scenario_trace.json').exists()
    private=tmp_path/'private';export_run(source,private,include_private=True)
    assert read(private/'private_scenario_trace.json')['private'] is True
    assert 'private_scenario_trace.json' in read(private/'export_manifest.json')['files']
