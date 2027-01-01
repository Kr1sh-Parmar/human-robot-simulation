from pathlib import Path
import pytest
from hrc_studio.config import load_config, parse_config, ConfigError
from hrc_studio.collaboration import CollaborationSession

P = Path(__file__).resolve().parents[1] / 'configs/assembly_collaboration_worker_pacing.json'


def test_worker_clock_and_observation_boundary():
    config = load_config(P)
    session = CollaborationSession(config)
    initial = session.worker.fatigue
    session.advance(301)
    assert session.worker_runtime.tick == session.tick == 301
    assert session.worker.fatigue < initial
    assert session.record()['collaboration']['worker_pacing'] is True
    assert 'private_worker_trace' not in session.record()
    assert 'private_sample' not in str(session.record())
    assert session.research_record()['private_worker_trace'] == []
    session.reset()
    assert session.worker_runtime.tick == 0
    assert session.worker.fatigue == initial


def test_unavailable_worker_held_out_of_candidates_and_unguarded_rejected():
    raw = load_config(P).to_dict()
    raw['models']['human_behaviour']['parameters']['absence_probability'] = 1.0
    session = CollaborationSession(parse_config(raw))
    assert 'human' not in session._available()
    session.advance(301)
    candidates = session.coordinator.candidates(session.backend.snapshot(), available_agents=session._available(), held_parts=session._held())
    assert all(not c.feasible for c in candidates if c.executor_id == 'human')
    raw['scene']['parameters']['workspace_guarded'] = False
    with pytest.raises(ConfigError, match='worker pacing requires guarded'): CollaborationSession(parse_config(raw))

