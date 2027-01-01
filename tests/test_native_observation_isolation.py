"""Native pre-outcome hidden-state intervention: policy-visible inputs unchanged."""
from dataclasses import replace
from pathlib import Path
from hrc_studio.config import load_config,parse_config
from hrc_studio.collaboration import CollaborationSession
from hrc_studio.core.rng import KeyedRNG
ROOT=Path(__file__).resolve().parents[1]

def test_native_first_decision_invariant_to_unobserved_worker_truth_and_future_fault_draw():
    raw=load_config(ROOT/'configs/assembly_collaboration_flexible.json').to_dict()
    raw['scene']['parameters']['robot_grasp_fault']={'tasks':['A2'],'attempts':[1],'probability':0.5}
    a,b=(CollaborationSession(parse_config(raw)) for _ in range(2))
    for s in (a,b):s.advance(300)
    # Hidden worker fatigue, workload, skill and error probability can differ.
    # Availability, all physical state and observed history are held constant.
    b.worker=replace(b.worker,fatigue=.98,workload=.95,skill=.05,error_probability=.90)
    b.scenario.rng=KeyedRNG(987654)
    assert a.worker!=b.worker
    assert a.backend.snapshot()==b.backend.snapshot()
    assert a._available()==b._available()
    for s in (a,b):s.advance()
    assert len(a.decisions)==len(b.decisions)==1
    assert a.decisions==b.decisions and a.belief==b.belief
    assert a.scenario.private_draws and b.scenario.private_draws
    assert a.scenario.private_draws[0]['draw']!=b.scenario.private_draws[0]['draw']
    assert not a.outcomes and not b.outcomes
