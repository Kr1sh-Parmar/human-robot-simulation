import os
from pathlib import Path
import json
import csv
import hashlib

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PySide6.QtWidgets import QApplication
from hrc_studio.experiments.matched import run, read, atomic_write, digest
from hrc_studio.experiments.replay import load_replay, comparison_rows, export_comparison, _parse_trial
from hrc_studio.ui.replay import ReplayDialog

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'configs/matched_flexible_pilot.json'


@pytest.fixture(scope='module')
def recorded(tmp_path_factory):
    path=tmp_path_factory.mktemp('replay_trials')
    raw=read(BASE)
    raw['base']['physics']['max_steps']=802
    # Tail overlap schedules A1 first. An intentionally short prefix exercises
    # changing recorded mocap rotations, not successful full assembly.
    raw['base']['scene']['parameters']=read(ROOT/'configs/assembly_collaboration_tail_overlap.json')['scene']['parameters']
    raw['trajectory_interval_ticks']=100
    raw['conditions']=[
        {'id':'human','authority':'fixed_human','allocation':{'id':'human_first','version':'1','parameters':{}}},
        {'id':'robot','authority':'fixed_robot','allocation':{'id':'robot_first','version':'1','parameters':{}}}
    ]
    result=run(raw,path)
    assert all(r['status']=='executed' for r in result['rows']),result
    return path


def test_native_exact_pose_round_trip_and_same_seed_comparison(recorded,tmp_path):
    r=load_replay(recorded)
    assert len(r.trials)==2 and all(t.has_native_pose for t in r.trials)
    a,b=r.trials
    assert r.same_seed_peers(a)==(b,)
    assert a.ticks==(0,100,200,300,400,500,600,700,800,802)
    assert a.at_or_before(199)['tick']==100
    errors=[]
    for t in r.trials:
        pose=r.open_pose(t)
        for f in t.frames:
            errors.append(pose.apply(f))
            assert np.array_equal(pose.data.mocap_pos,np.asarray(f['mocap_pos']))
            assert np.array_equal(pose.data.qpos,np.asarray(f['qpos']))
            assert np.array_equal(pose.data.qvel,np.asarray(f['qvel']))
            assert pose.data.time==f['physics_time_s']
            assert pose.data.ncon==f['contacts']
        assert any(e['group']=='decision' for e in t.events)
        # Seeking backwards restores samples; no step toward requested state.
        pose.apply(t.frames[2]);assert pose.last_tick==200
    assert np.max(errors)<1e-8
    asset='assets/workcells/'+a.asset
    original=r.manifest['provenance']['files'][asset]
    r.manifest['provenance']['files'][asset]='0'*64
    with pytest.raises(ValueError,match='asset checksum mismatch'):r.open_pose(a)
    r.manifest['provenance']['files'][asset]=original
    assert any(a.frames[0]['mocap_quat']!=f['mocap_quat'] for f in a.frames[1:]), 'human orientation should change'
    rows=comparison_rows(a,b);path=tmp_path/'samples.csv'
    assert export_comparison(path,a,b)==len(rows)==20
    with path.open() as f: exported=list(csv.DictReader(f))
    assert exported[0]['minimum_clearance_so_far_m']=='' and int(exported[-1]['tick'])==802
    assert {int(r['seed']) for r in exported}=={42}
    with pytest.raises(FileExistsError):export_comparison(path,a,b)


def test_corrupt_frame_and_envelope_refused(recorded,tmp_path):
    r=load_replay(recorded); t=r.trials[0]
    env=read(recorded/(t.trial_id+'.json'));p=env['payload']
    p['trace']['offline_physical_trajectory'][1]['qpos'][0]+=1
    with pytest.raises(ValueError,match='frame checksum'):_parse_trial(p['trial'],p,'f'*64)
    # An internally rehashed sample with an inconsistent body pose is still
    # detected by physical reconstruction, not simply displayed as valid.
    pose=r.open_pose(t)
    f=p['trace']['offline_physical_trajectory'][1]
    f['replay_sha256']=digest({k:v for k,v in f.items() if k!='replay_sha256'})
    with pytest.raises(ValueError,match='geometry'):pose.apply(f)
    copied=tmp_path/'copy';copied.mkdir()
    for path in recorded.iterdir():
        if path.is_file():(copied/path.name).write_bytes(path.read_bytes())
    atomic_write(copied/(t.trial_id+'.json'),env)
    with pytest.raises(RuntimeError,match='integrity mismatch'):load_replay(copied)


def test_replay_native_ui_seek_bookmarks_chart(recorded,tmp_path):
    app=QApplication.instance() or QApplication([])
    d=ReplayDialog(directory=recorded)
    try:
        d.show();app.processEvents()
        assert d.pose is not None and d.viewport.ready,d.viewport.error
        d.peers.setCurrentIndex(1)
        assert d.peer_pose is not None and d.peer_viewport.ready,d.peer_viewport.error
        d.slider.setValue(4)
        assert d.pose.last_tick==400 and d.peer_pose.last_tick==400
        assert d.add_bookmark() and not d.add_bookmark()
        d.slider.setValue(9)
        d._jump_bookmark(d.bookmarks.item(0))
        assert d.slider.value()==4 and d.pose.last_tick==400
        m=tmp_path/'bookmarks.json';d.export_bookmarks(m)
        assert json.loads(m.read_text())['bookmarks'][0]['tick']==400
        d.bookmark_records.clear();d.bookmarks.clear()
        assert d.import_bookmarks(m)==1 and d.import_bookmarks(m)==0
        bad=tmp_path/'bad_mark.json';content=json.loads(m.read_text());content['bookmarks'][0]['state_sha256']='0'*64
        bad.write_text(json.dumps(content))
        with pytest.raises(ValueError,match='sample checksum'):d.import_bookmarks(bad)
        png=tmp_path/'chart.png';d.chart.export_png(png)
        assert png.read_bytes().startswith(b'\x89PNG') and png.stat().st_size>1000
        assert 'tick 400' in d.clock.text() and 'decision' in d.events.toPlainText()
    finally:d.close();app.processEvents()


def test_legacy_metadata_only(recorded,tmp_path):
    # Derive the historical field layout from actual native records, retaining
    # all original sample and event values. Does not require a bundled result.
    dest=tmp_path/'legacy';dest.mkdir()
    for path in recorded.iterdir():
        if path.is_file():(dest/path.name).write_bytes(path.read_bytes())
    for path in dest.glob('*--*.json'):
        env=read(path)
        for frame in env['payload']['trace']['offline_physical_trajectory']:
            for key in ('replay_schema_version','layout_asset','mocap_pos','mocap_quat','body_quaternions',
                        'equality_active','physics_time_s','replay_sha256'):
                frame.pop(key)
        env['sha256']=digest(env['payload'])
        atomic_write(path,env)
    r=load_replay(dest)
    assert len(r.trials)==2 and not r.trials[0].has_native_pose
    assert r.trials[0].ticks[-1]==802
    assert any(e['group']=='decision' for e in r.trials[0].events)
    with pytest.raises(ValueError,match='Legacy'):r.open_pose(r.trials[0])
