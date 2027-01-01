"""Closed-loop collaboration evidence; tests do not claim complete assembly."""
from pathlib import Path
import pytest
from hrc_studio.config import load_config, parse_config, ConfigError
from hrc_studio.collaboration import CollaborationSession

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_authority_config_is_replaceable():
    raw = load_config(CONFIGS / "assembly_collaboration_demo.json").to_dict()
    raw["models"]["authority"] = {"id":"shared", "version":"1", "parameters":{"switch_cost_s":2.5}}
    session = CollaborationSession(parse_config(raw))
    assert session.arbiter.mode == "shared"
    assert session.arbiter.switch_cost_s == 2.5
    raw["scene"]["parameters"]["authority_mode"] = "adaptive"
    with pytest.raises(ConfigError, match="choose an authority"):
        CollaborationSession(parse_config(raw))


def test_native_interruption_cancels_releases_resumes_and_retries():
    session = CollaborationSession(load_config(CONFIGS / "assembly_collaboration_interrupt.json"))
    session.advance(500)
    trace = session.research_record()
    assert session.tick == 500
    events = trace["task_events"]
    assert [(e["kind"], e["tick"]) for e in trace["safety_events"]] == [("protective_stop",400),("resume",474)]
    assert sum(e["kind"] == "failure_released" for e in events) == 2
    assert sum(e["kind"] == "dispatch" for e in events) == 4
    assert all(not o["success"] for o in trace["outcome_trace"])
    assert len(trace["outcome_trace"]) == 2
    assert len(trace["execution_trace"]) == 2
    assert {e["attempt_id"] for e in trace["execution_trace"]} == {"A1:1", "A2:1"}
    assert all(not e["result"]["success"] for e in trace["execution_trace"])
    assert not trace["final"]["collaboration"]["assembly_complete"]
    assert set(trace["final"]["collaboration"]["active"]) == {"human", "robot"}
    assert trace["final"]["physics_time_s"] == pytest.approx(1.0)


def test_native_moving_obstacle_interrupts_guarded_dispatch_and_retries():
    session = CollaborationSession(load_config(CONFIGS / "assembly_collaboration_intrusion.json"))
    session.advance(1600)
    trace = session.research_record()
    state = trace["final"]["collaboration"]
    assert state["layout_asset"] == "assembly_human_intrusion_v1.xml"
    assert state["intrusion"]["stage"] == "complete"
    assert state["minimum_obstacle_clearance_m"] == pytest.approx(.09, abs=1e-6)
    stops = [event for event in trace["safety_events"] if event["kind"] == "protective_stop"]
    resumes = [event for event in trace["safety_events"] if event["kind"] == "resume"]
    assert len(stops) == len(resumes) == 1
    assert stops[0]["reason"] == "obstacle_proximity" and stops[0]["tick"] == 930
    assert 0 < stops[0]["obstacle_distance_m"] <= .10
    assert resumes[0]["tick"] == 1083 and resumes[0]["obstacle_distance_m"] >= .12
    dispatch = [event for event in trace["task_events"] if event["kind"] == "dispatch"]
    assert [(event["attempt_id"],event["tick"]) for event in dispatch] == [("A2:1",300),("A2:2",1100)]
    assert any(e["kind"] == "failure_released" and e["attempt_id"] == "A2:1" for e in trace["task_events"])
    assert len(trace["outcome_trace"]) == 1 and not trace["outcome_trace"][0]["success"]
    assert state["active"]["robot"]["task_id"] == "A2" and state["overlap_ticks"] == 0
    assert not state["assembly_complete"]
    session.reset()
    assert session.intrusion.status.stage == "waiting" and not session.intrusion.events
