"""Native robot block capabilities using tested grip geometry and shared ticks."""
from pathlib import Path
import numpy as np
import pytest
import mujoco

from hrc_studio.physics import MujocoBackend
from hrc_studio.robot.manipulation import PickPlaceController, PickPlaceSpec, robot_task_spec
from hrc_studio.task.graph import assembly_graph, BASE
from hrc_studio.task.verification import verify_placements
from hrc_studio.task.safety import SafetySupervisor


SCENE = Path(__file__).resolve().parents[1] / "assets/workcells/assembly_human_v1.xml"


def test_robot_task_profiles_are_explicit_and_closed():
    assert robot_task_spec("A2") == PickPlaceSpec()
    assert robot_task_spec("A3").object_name == "left_block"
    assert robot_task_spec("A4").object_name == "right_block"
    for task in ("A1", "A6", "A8", "invalid"):
        with pytest.raises(ValueError, match="No tested"):
            robot_task_spec(task)
    for invalid in (float("nan"), -.021, .021):
        with pytest.raises(ValueError):
            PickPlaceSpec(grasp_tcp_z_offset_m=invalid)
    for invalid in (0., -1., 256., float("nan")):
        with pytest.raises(ValueError):
            PickPlaceSpec(opening_command=invalid)
    with pytest.raises(ValueError):
        PickPlaceSpec(opening_command=160., closing_command=170.)
    for invalid in (("cover",), ("",), ("base", "base"), "base_jig"):
        with pytest.raises(ValueError):
            PickPlaceSpec(destination_contact_supports=invalid)


def test_native_sequential_block_transfers_with_base_preplaced():
    """A3 and A4 start with their physical prerequisite in the initial fixture.

    This is an explicitly pre-seated base test fixture, NOT a simulated A1
    success. Every subsequent motion/placement is contact/actuator physics.
    """
    b = MujocoBackend.from_xml_path(SCENE, reset_keyframe="panda_home")
    addr = int(b.model.jnt_qposadr[b.model.joint("base_free").id])
    b.data.qpos[addr:addr+7] = [0., -.18, .919, 1., 0., 0., 0.]
    mujoco.mj_forward(b.model, b.data)
    b.step(300)
    assert verify_placements((BASE,), b.snapshot(), held_parts=frozenset()).passed
    graph = assembly_graph()
    safety = SafetySupervisor(b)
    completed = [BASE]
    for task, seed in (("A3",11),("A4",42)):
        c = PickPlaceController(b, robot_task_spec(task), seed=seed)
        saw_grasp = False
        minimum = safety.config.measurement_limit_m
        for _ in range(20000):
            if c.status.terminal:
                break
            reading = safety.observe()
            minimum = min(minimum, reading.human_robot_distance_m)
            assert reading.permit_motion, reading
            c.set_speed_factor(reading.speed_limit_factor)
            before = b.tick
            prepared = c.prepare_tick()
            assert b.tick == before
            if prepared:
                b.step()
                c.finish_tick()
                assert b.tick == before+1
                if c.status.stage == "lift":
                    saw_grasp = True
                    assert c.held_parts == (c.spec.object_name,)
        assert c.status.state == "completed", c.status
        assert c.status.max_lift_m >= .06 and saw_grasp
        assert c.status.stable_ticks >= 250
        assert c.held_parts == ()
        assert minimum >= safety.config.stop_distance_m
        completed.append(graph.by_id[task].completion[-1])
        checked = verify_placements(tuple(completed), b.snapshot(), held_parts=frozenset())
        assert checked.passed, checked.reasons
        print(task, c.status, "min separation lower bounded/capped at", minimum, flush=True)
