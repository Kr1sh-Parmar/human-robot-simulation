"""Admission and capability integration at the native scheduler boundary."""
from pathlib import Path
import pytest
from hrc_studio.collaboration import CollaborationSession
from hrc_studio.config import ConfigError, load_config, parse_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_guarded_native_dispatch_masks_human_until_verified_park():
    session = CollaborationSession(load_config(CONFIGS / "assembly_collaboration_guarded.json"))
    session.advance(350)
    state = session.record()["collaboration"]
    assert state["workspace_guarded"]
    assert set(state["active"]) == {"robot"}
    assert state["overlap_ticks"] == 0
    assert state["minimum_clearance_m"] >= .20
    first = session.decisions[0]["decision"]
    assert first["selected_action_id"] == "A2:robot"
    rejected = next(e["candidate"] for e in first["evaluations"] if e["candidate"]["action_id"] == "A1:human")
    assert not rejected["feasible"] and "park" in rejected["rejection_reason"]
    assert not session.research_record()["safety_events"]
    session.reset()
    assert session.park_ticks == 0 and not session.workspace_events


def test_flexible_capability_expansion_is_explicit_and_guarded():
    config = load_config(CONFIGS / "assembly_collaboration_flexible.json")
    session = CollaborationSession(config)
    for task in ("A3", "A4"):
        assert {(task, "human"), (task, "robot")} <= set(session.capabilities)
    assert not session.record()["collaboration"]["assembly_complete"]
    raw = config.to_dict()
    raw["scene"]["parameters"]["workspace_guarded"] = False
    with pytest.raises(ConfigError, match="guarded workspace"):
        CollaborationSession(parse_config(raw))
    legacy = CollaborationSession(load_config(CONFIGS / "assembly_collaboration_demo.json"))
    assert ("A4", "human") not in legacy.capabilities and ("A3", "robot") not in legacy.capabilities


def test_five_task_configuration_requires_explicit_insert_profile():
    session = CollaborationSession(load_config(CONFIGS / "assembly_collaboration_five_task.json"))
    assert ("A5", "robot") in session.capabilities
    assert not any(task in ("A6", "A7", "A8") for task, _ in session.capabilities)
    assert ("A5", "robot") not in CollaborationSession(load_config(CONFIGS / "assembly_collaboration_flexible.json")).capabilities


def test_full_profile_is_separately_versioned_and_requires_guarded_prior_recipes():
    config = load_config(CONFIGS / "assembly_collaboration_full.json")
    session = CollaborationSession(config)
    assert session.layout_asset == "assembly_human_v2.xml"
    assert {("A6","human"),("A7","robot"),("A8","human")} <= set(session.capabilities)
    assert not session.record()["collaboration"]["assembly_complete"]
    previous = CollaborationSession(load_config(CONFIGS / "assembly_collaboration_five_task.json"))
    assert previous.layout_asset == "assembly_human_v1.xml"
    assert not any(task in ("A6","A7","A8") for task, _ in previous.capabilities)
    raw = config.to_dict()
    raw["scene"]["parameters"]["insert_staging"] = False
    with pytest.raises(ConfigError, match="full assembly requires"):
        CollaborationSession(parse_config(raw))
