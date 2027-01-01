"""Native shared-clock robot parking acceptance checks."""
import numpy as np
import pytest
import mujoco
from hrc_studio.human.motion import human_workcell_backend
from hrc_studio.robot.parking import (PARK_Q, RobotParkingController, is_robot_parked)


def test_park_proof_checks_rest_pose_open_gripper_and_proximity():
    b = human_workcell_backend()
    assert is_robot_parked(b)
    p = RobotParkingController(b)
    assert not p.prepare_tick()
    assert p.status.state == "completed"
    b.data.qvel[0] = .05
    assert not is_robot_parked(b)
    b.reset()
    b.data.ctrl[7] = 0
    assert not is_robot_parked(b)
    assert RobotParkingController(b).status.state == "failed"
    b.reset()
    # Intrusion fixture: human hand at robot link; no controller grants clearance.
    hand = mujoco.mj_name2id(b.model, mujoco.mjtObj.mjOBJ_BODY, "human_hand")
    link = mujoco.mj_name2id(b.model, mujoco.mjtObj.mjOBJ_BODY, "panda_hand")
    b.data.mocap_pos[b.model.body_mocapid[hand]] = b.data.xpos[link]
    mujoco.mj_forward(b.model, b.data)
    assert not is_robot_parked(b)
    p = RobotParkingController(b)
    assert not p.prepare_tick()
    assert p.status.state == "failed"
    assert b.tick == 0


def test_physical_park_uses_shared_clock_and_actuators():
    b = human_workcell_backend()
    # Native settle at original arm controls leads to actual joint offset.
    for _ in range(300):
        b.step()
    initial_q = b.data.qpos[:7].copy()
    assert not is_robot_parked(b)
    p = RobotParkingController(b,seed=42)
    p.set_speed_factor(.5)
    with pytest.raises(ValueError):
        p.set_speed_factor(0)
    assert p.prepare_tick()
    assert b.tick == 300
    assert np.array_equal(initial_q,b.data.qpos[:7])
    b.step(); p.finish_tick()
    while not p.status.terminal:
        if p.prepare_tick():
            b.step(); p.finish_tick()
        assert b.tick <= 3000
    assert p.status.state == "completed", p.status
    assert is_robot_parked(b)
    assert np.linalg.norm(initial_q-b.data.qpos[:7]) > .003
    assert b.tick > 300
    assert np.max(np.abs(b.data.qpos[:7]-PARK_Q)) <= .005


def test_parking_refuses_unowned_step_and_cancels_without_position_assignment():
    b = human_workcell_backend()
    p = RobotParkingController(b)
    b.step()
    assert not p.prepare_tick()
    assert p.status.state == "failed"
    b.reset()
    for _ in range(300):b.step()
    p = RobotParkingController(b)
    assert p.prepare_tick()
    before = b.data.qpos.copy()
    p.cancel()
    assert p.status.state == "cancelled"
    assert not p.prepare_tick()
    assert np.array_equal(before, b.data.qpos)
    assert b.tick == 300

