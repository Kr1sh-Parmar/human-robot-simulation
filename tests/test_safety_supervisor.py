"""Native MuJoCo safety checks; test-only intrusion uses explicit mocap geometry."""
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from hrc_studio.core.contracts import ActionCandidate
from hrc_studio.human import human_workcell_backend
from hrc_studio.physics import MujocoBackend
from hrc_studio.task.safety import SafetyConfig, SafetySupervisor


def _scene():
    backend = MujocoBackend.from_xml_string("""
    <mujoco model="native-safety-test">
      <option gravity="0 0 0" timestep=".002"/>
      <worldbody>
        <body name="panda_test"><geom name="robot" type="sphere" size=".05"/></body>
        <body name="human_test" mocap="true" pos=".30 0 0">
          <geom name="human" type="sphere" size=".05"/>
          <geom name="visual_only" type="sphere" size="1" contype="0" conaffinity="0"/>
        </body>
        <body name="intrusion_test" mocap="true" pos="1 0 0">
          <geom name="intrusion" type="sphere" size=".05"/>
        </body>
      </worldbody>
    </mujoco>""")
    return backend


def _test_config(**kwargs):
    return SafetyConfig(stop_distance_m=.025, resume_distance_m=.045,
                        measurement_limit_m=.20, slow_distance_m=.10, **kwargs)


def _move(backend, name, pos):
    index = int(backend.model.body_mocapid[backend.model.body(name).id])
    backend.data.mocap_pos[index] = pos


def test_human_robot_signed_native_distance_and_no_visual_mesh_collision():
    b = _scene()
    s = SafetySupervisor(b, _test_config())
    assert s.monitored_geometry_counts == (1, 1, 1)
    assert not s.observe().stopped
    _move(b, "human_test", [.12, 0, 0])
    r = s.observe(refresh_kinematics=True)
    assert r.human_robot_distance_m == pytest.approx(.02, abs=1e-8)
    assert r.stopped
    assert r.reason == "human_robot_proximity"
    assert r.human_robot_pair.geom_a == "robot"
    _move(b, "human_test", [.08, 0, 0])
    r = s.observe(refresh_kinematics=True)
    assert r.human_robot_distance_m == pytest.approx(-.02, abs=1e-8)
    assert r.stopped and r.reason == "human_robot_penetration"
    assert b.tick == 0  # monitor never advances the engine


def test_hysteresis_same_tick_and_skipped_tick_not_counted_as_clear_dwell():
    b = _scene()
    s = SafetySupervisor(b, _test_config(clear_ticks_required=3))
    _move(b, "human_test", [.12, 0, 0])
    assert s.observe(refresh_kinematics=True).stopped
    # Between stop/resume thresholds is insufficient.
    _move(b, "human_test", [.135, 0, 0])
    assert s.observe(refresh_kinematics=True).clear_ticks == 0
    _move(b, "human_test", [.16, 0, 0])
    for _ in range(4):
        assert s.observe(refresh_kinematics=True).clear_ticks == 1
    b.step(2)
    assert s.observe().clear_ticks == 1  # missing tick cannot prove dwell
    b.step()
    assert s.observe().clear_ticks == 2
    assert s.observe().stopped
    b.step()
    assert not s.observe().stopped
    assert s.permit_motion
    assert [e.kind for e in s.events if e.kind != "stop_reason_changed"] == ["protective_stop", "resume"]


def test_obstacle_intrusion_external_request_and_dispatch_mask():
    b = _scene()
    s = SafetySupervisor(b, _test_config(clear_ticks_required=2))
    candidates = (
        ActionCandidate("A2:robot", "dispatch", "A2", "robot"),
        ActionCandidate("A3:human", "dispatch", "A3", "human", False, "lock"),
        ActionCandidate("wait", "wait"),
    )
    assert s.evaluate(b.snapshot(), candidates) == candidates
    _move(b, "intrusion_test", [.12, 0, 0])
    r = s.observe(refresh_kinematics=True)
    assert r.obstacle_distance_m == pytest.approx(.02)
    assert r.obstacle_pair.body_b == "intrusion_test"
    assert r.stopped
    result = s.evaluate(b.snapshot(), candidates)
    assert result[0].feasible is False and "obstacle_proximity" in result[0].rejection_reason
    assert result[1:] == candidates[1:]
    _move(b, "intrusion_test", [1, 0, 0])
    s.request_stop("operator interruption")
    b.step()
    assert s.observe().stopped
    assert "operator interruption" in s.observe().reason
    assert s.clear_external_stop().stopped
    b.step()
    assert s.observe().permit_motion


def test_real_panda_and_human_intrusion_preflight_no_simulated_step():
    b = human_workcell_backend()
    s = SafetySupervisor(b, SafetyConfig(clear_ticks_required=2))
    clear = s.observe()
    robot_count, human_count, _ = s.monitored_geometry_counts
    assert robot_count >= 20 and human_count >= 10
    assert clear.permit_motion
    hand = b.model.body("human_hand").id
    mocap = int(b.model.body_mocapid[hand])
    old = b.data.mocap_pos[mocap].copy()
    robot_hand = b.data.xpos[b.model.body("panda_hand").id].copy()
    # Inject an intentionally impossible test-only hand position before a
    # physical integration step. This is a geometric stop test, not a human action.
    b.data.mocap_pos[mocap] = robot_hand
    r = s.observe(refresh_kinematics=True)
    assert r.stopped and r.human_robot_distance_m < 0
    assert r.human_robot_pair.body_b.startswith("human_")
    assert b.tick == 0
    b.data.mocap_pos[mocap] = old
    assert s.observe(refresh_kinematics=True).stopped
    b.step()
    assert s.observe().permit_motion


def test_actual_obstacle_scene_and_stale_snapshot_rejection():
    root = Path(__file__).resolve().parents[1]
    b = MujocoBackend.from_xml_path(root / "assets/workcells/assembly_obstacle_v1.xml",
                                   reset_keyframe="panda_home")
    s = SafetySupervisor(b)
    robot_count, human_count, obstacle_count = s.monitored_geometry_counts
    assert robot_count >= 20 and human_count == 0 and obstacle_count == 1
    r = s.observe()
    assert r.human_robot_distance_m is None
    assert r.obstacle_distance_m is not None
    old = b.snapshot()
    b.step()
    with pytest.raises(ValueError, match="current trusted"):
        s.evaluate(old, ())
    s.observe()
    b.reset()
    with pytest.raises(ValueError, match="backwards"):
        s.observe()
    s.reset()
    assert s.observe().tick == 0


@pytest.mark.parametrize("kwargs", [
    {"stop_distance_m": .13}, {"resume_distance_m": .3}, {"clear_ticks_required": 0},
    {"clear_ticks_required": True}, {"measurement_limit_m": float("nan")},
])
def test_invalid_safety_config(kwargs):
    with pytest.raises(ValueError):
        SafetyConfig(**kwargs)

def test_default_h03_stop_and_slow_thresholds():
    b = _scene()
    s = SafetySupervisor(b, SafetyConfig(clear_ticks_required=2))
    _move(b, "human_test", [.31, 0, 0])
    r = s.observe(refresh_kinematics=True)
    assert r.permit_motion and r.speed_limit_factor == 1
    _move(b, "human_test", [.25, 0, 0])
    r = s.observe(refresh_kinematics=True)
    assert r.permit_motion and r.speed_limit_factor == .5
    assert r.reason == "slow_proximity"
    _move(b, "human_test", [.19, 0, 0])
    r = s.observe(refresh_kinematics=True)
    assert not r.permit_motion and r.speed_limit_factor == 0
    _move(b, "human_test", [.25, 0, 0])
    s.observe(refresh_kinematics=True)
    b.step()
    assert s.observe().speed_limit_factor == .5
    _move(b, "human_test", [.31, 0, 0])
    assert s.observe(refresh_kinematics=True).speed_limit_factor == 1
    assert [e.kind for e in s.events] == ["speed_reduced", "protective_stop", "resume", "speed_restored"]
