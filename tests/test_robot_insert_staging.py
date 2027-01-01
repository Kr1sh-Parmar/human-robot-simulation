"""Native two-part A5 composite execution and failure/custody contract."""
from pathlib import Path
from dataclasses import asdict
import json
import pytest
import mujoco

from hrc_studio.physics import MujocoBackend
from hrc_studio.robot.execution import InsertStagingController, robot_task_controller
from hrc_studio.task.graph import COVER_STAGE, I1_STAGE, I2_STAGE
from hrc_studio.task.verification import verify_placements
from hrc_studio.task.safety import SafetySupervisor

SCENE = Path(__file__).resolve().parents[1] / "assets/workcells/assembly_human_v1.xml"


def _backend():
    return MujocoBackend.from_xml_path(SCENE, reset_keyframe="panda_home")


def _preplaced_cover(b):
    addr = int(b.model.jnt_qposadr[b.model.joint("cover_free").id])
    b.data.qpos[addr:addr+7] = [.02, .05, .916, 1., 0., 0., 0.]
    mujoco.mj_forward(b.model, b.data)
    b.step(300)


def _drive(b, c, safety, *, stop_after_grasp=False):
    min_sep = safety.config.measurement_limit_m
    for _ in range(40000):
        if c.status.terminal:
            break
        reading = safety.observe()
        assert reading.permit_motion, reading
        min_sep = min(min_sep, reading.human_robot_distance_m)
        c.set_speed_factor(reading.speed_limit_factor)
        before = b.tick
        prepared = c.prepare_tick()
        assert b.tick == before
        if prepared:
            b.step()
            c.finish_tick()
            assert b.tick == before+1
            if stop_after_grasp and c.held_parts:
                break
        if isinstance(c, InsertStagingController) and len(c.component_results)==1:
            # The first individual transfer has completed but A5 cannot yet
            # report terminal completion.
            assert not c.status.terminal
    return min_sep


def test_requires_staged_cover_and_fails_closed_without_advancing():
    b = _backend()
    c = robot_task_controller(b, "A5")
    assert not c.prepare_tick()
    assert c.status.state == "failed"
    assert "prerequisite" in c.status.reason
    assert b.tick == 0 and c.held_parts == ()


def test_native_composite_A5_after_real_A2():
    b = _backend()
    b.step(300)
    safety = SafetySupervisor(b)
    cover = robot_task_controller(b,"A2",seed=42)
    _drive(b,cover,safety)
    assert cover.status.state == "completed",cover.status
    assert verify_placements((COVER_STAGE,), b.snapshot(), held_parts=frozenset()).passed
    composite = robot_task_controller(b,"A5",seed=42)
    separation = _drive(b,composite,safety)
    assert composite.status.state == "completed", composite.status
    assert len(composite.component_results) == 2
    assert all(s.state=="completed" and s.max_lift_m>=.06 and s.stable_ticks>=250
               for s in composite.component_results)
    assert composite.held_parts == ()
    check = verify_placements((COVER_STAGE,I1_STAGE,I2_STAGE), b.snapshot(), held_parts=frozenset())
    assert check.passed, check.reasons
    print("A5", [asdict(s) for s in composite.component_results], "minsep",separation,flush=True)
    # An already physically staged A5 completes with zero new transfers; this
    # is a retry/resume path, not a new physical nominal trial.
    repeat=robot_task_controller(b,"A5",seed=42)
    before=b.tick
    assert repeat.prepare_tick() is False
    assert repeat.status.state=="completed"
    assert repeat.component_results==[]
    assert b.tick==before


def test_composite_cancel_preserves_child_grasp_and_clock():
    b = _backend()
    _preplaced_cover(b)
    c=robot_task_controller(b,"A5",seed=11)
    _drive(b,c,SafetySupervisor(b),stop_after_grasp=True)
    assert c.status.state=="running", c.status
    assert c.held_parts==("insert_1",)
    before=b.tick
    assert c.cancel().state=="cancelled"
    assert c.held_parts==("insert_1",)
    assert c.prepare_tick() is False
    assert b.tick==before
    assert c.component_results==[]
