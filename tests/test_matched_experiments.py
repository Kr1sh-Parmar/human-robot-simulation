import copy
from pathlib import Path
import pytest
from hrc_studio.experiments.matched import design, read, run, atomic_write, metrics
from hrc_studio.config import ConfigError

BASE = Path(__file__).resolve().parents[1] / "configs/matched_flexible_pilot.json"


def test_design_matches_scene_seed_and_model():
    raw = read(BASE)
    trials = design(raw)
    assert len(trials) == 2
    configs = [x["config"] for x in trials]
    for c in configs:
        c.pop("name")
        c["scene"]["parameters"].pop("authority_mode")
    assert configs[0] == configs[1]
    bad = copy.deepcopy(raw); bad["seeds"] *= 2
    with pytest.raises(ConfigError): design(bad)
    bad = copy.deepcopy(raw); bad["conditions"][1] = dict(bad["conditions"][0], id="other")
    with pytest.raises(ConfigError): design(bad)


def test_native_resume_and_corruption(tmp_path):
    raw = read(BASE)
    raw["base"]["physics"]["max_steps"] = 302
    partial = run(raw, tmp_path, max_new=1)
    assert not partial["complete"] and partial["retained_trials"] == 1
    path = tmp_path / (partial["rows"][0]["trial"]["id"] + ".json")
    before = path.read_bytes()
    final = run(raw, tmp_path)
    assert final["complete"] and final["retained_trials"] == 2
    assert before == path.read_bytes()
    for row in final["rows"]:
        assert row["status"] == "executed", row
        assert not row["metrics"]["assembly_complete"]
        assert not row["metrics"]["supported_scope_complete"]
        assert row["metrics"]["simulated_s"] == pytest.approx(.604)
    changed = copy.deepcopy(raw); changed["seeds"] = [43]
    with pytest.raises(RuntimeError, match="resume refused"): run(changed, tmp_path)
    obj = read(path); obj["payload"]["wall_s"] = 0.; atomic_write(path, obj)
    with pytest.raises(RuntimeError, match="integrity mismatch"): run(raw, tmp_path)


def test_no_false_full_completion_from_partial_scope():
    report = {"final": {"time_s": 2., "collaboration": {"validated_capabilities": [["A1", "human"]],
        "tasks": {"A1": "succeeded", "A2": "pending"}, "reservations": {}, "assembly_complete": False,
        "reason": "partial", "minimum_clearance_m": .25, "overlap_s": 0.}}, "outcome_trace": [],
        "decision_trace": [{"switched": True}], "safety_events": [{"kind": "protective_stop"}, {"kind": "resume"}]}
    row = metrics(report)
    assert row["supported_scope_complete"] and not row["assembly_complete"]
    assert row["protective_stops"] == row["authority_transfers"] == 1


def test_spawn_parallel_matches_sequential_and_resumes(tmp_path):
    raw = read(BASE)
    raw['seeds'] = [42, 43]
    raw['base']['physics']['max_steps'] = 310
    sequential = tmp_path / 'sequential'
    parallel = tmp_path / 'parallel'
    a = run(raw, sequential)
    b = run(raw, parallel, workers=2, max_new=2)
    assert b['retained_trials'] == 2 and not b['complete']
    retained = {p.name:p.read_bytes() for p in parallel.glob('*--*.json')}
    (parallel / 'pause.request').touch()
    paused = run(raw, parallel, workers=2)
    assert paused['pause_requested'] and paused['retained_trials'] == 2
    (parallel / 'pause.request').unlink()
    b = run(raw, parallel, workers=2)
    assert a['complete'] and b['complete'] and b['retained_trials']==4
    for p, content in retained.items(): assert (parallel/p).read_bytes()==content
    for t in design(raw):
        x=read(sequential/(t['id']+'.json'))['payload']
        y=read(parallel/(t['id']+'.json'))['payload']
        assert x['status']==y['status']=='executed'
        assert x['trace']==y['trace'] and x['metrics']==y['metrics']
    assert [x['trial']['id'] for x in b['rows']]==[x['id'] for x in design(raw)]


def test_inflight_pause_restarts_incomplete_native_episode(tmp_path, monkeypatch):
    from hrc_studio.collaboration import CollaborationSession
    raw=read(BASE); raw['base']['physics']['max_steps']=1100
    original=CollaborationSession.advance
    marker=tmp_path/'pause.request'
    def after_step(self, steps=1):
        result=original(self,steps)
        if self.tick>=1000 and not self.finished: marker.touch()
        return result
    with monkeypatch.context() as m:
        m.setattr(CollaborationSession,'advance',after_step)
        paused=run(raw,tmp_path)
    assert paused['pause_requested'] and paused['retained_trials']==0
    assert not list(tmp_path.glob('*--*.json'))
    marker.unlink()
    finished=run(raw,tmp_path)
    assert finished['complete'] and finished['retained_trials']==2
    assert all(r['metrics']['simulated_s']==pytest.approx(2.2) for r in finished['rows'])
