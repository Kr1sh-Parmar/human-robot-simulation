"""Bounded IK tests with independent nominal and native-MuJoCo FK references."""
from pathlib import Path
import math

import numpy as np
import mujoco
import pytest

from hrc_studio.physics import MujocoBackend
from hrc_studio.robot.ik import solve_ik, HOME, LOWER, UPPER
from hrc_studio.robot.panda import forward_kinematics, comparison_poses, PandaNativeModel


ROOT = Path(__file__).resolve().parents[1]


def rotation_angle(actual, expected):
    return math.acos(float(np.clip((np.trace(expected @ actual.T) - 1.) / 2., -1., 1.)))


def check_pose(result, goal_position, goal_rotation=None, *, frame="tcp", tol=.003, orientation_tol=.05):
    assert result.success, result
    assert result.q is not None
    q = np.asarray(result.q)
    assert np.all(LOWER <= q) and np.all(q <= UPPER)
    actual = forward_kinematics(q)[frame]
    assert np.linalg.norm(actual[:3, 3] - goal_position) <= tol + 1e-10
    if goal_rotation is not None:
        assert rotation_angle(actual[:3, :3], goal_rotation) <= orientation_tol + 1e-7


def test_20_independently_seeded_reference_poses():
    for index, q in enumerate(comparison_poses()):
        target = forward_kinematics(q)["tcp"]
        result = solve_ik(target[:3, 3], target[:3, :3], seed=index + 19)
        check_pose(result, target[:3, 3], target[:3, :3])


def test_position_only_and_alternate_hand_frame():
    target = forward_kinematics(HOME + .12)["hand"][:3, 3]
    result = solve_ik(target, frame="hand", position_tolerance=.0002)
    check_pose(result, target, frame="hand", tol=.0002)
    assert result.orientation_error_rad is None


def test_precise_orientation_near_pi_relative_rotation():
    q = HOME.copy()
    q[-1] += math.pi
    target = forward_kinematics(q)["tcp"]
    result = solve_ik(target[:3, 3], target[:3, :3], initial_q=HOME,
                      position_tolerance=.0002, orientation_tolerance=.005)
    check_pose(result, target[:3, 3], target[:3, :3], tol=.0002, orientation_tol=.005)


def test_rotated_world_base_transform():
    angle = .65
    base = np.eye(4)
    base[:3, :3] = [[math.cos(angle), -math.sin(angle), 0.],
                    [math.sin(angle), math.cos(angle), 0.], [0., 0., 1.]]
    base[:3, 3] = [-.22, .17, .83]
    local = forward_kinematics(HOME + .1)["flange"]
    world = base @ local
    result = solve_ik(world[:3, 3], world[:3, :3], base_transform=base, frame="flange")
    check_pose(result, local[:3, 3], local[:3, :3], frame="flange")


def test_reproducible_bounded_restarts_and_feasibility():
    target = forward_kinematics(comparison_poses()[3])["tcp"]
    visited = []

    def reject_first(q):
        visited.append(q)
        return len(visited) >= 2

    first = solve_ik(target[:3, 3], target[:3, :3], seed=22,
                     feasibility=reject_first, restarts=16)
    assert len(visited) >= 2
    check_pose(first, target[:3, 3], target[:3, :3])
    expected = tuple(visited)
    visited.clear()
    second = solve_ik(target[:3, 3], target[:3, :3], seed=22,
                      feasibility=reject_first, restarts=16)
    assert first == second
    assert tuple(visited) == expected


def test_endpoint_rejection_does_not_return_command():
    target = forward_kinematics(HOME)["tcp"]
    result = solve_ik(target[:3, 3], target[:3, :3],
                      feasibility=lambda q: False, restarts=3)
    assert not result.success and result.q is None
    assert result.reason == "endpoint_rejected_by_feasibility"


def test_unreachable_conservative_bound():
    result = solve_ik([3., 0., 0.])
    assert not result.success and result.q is None
    assert result.iterations == 0
    assert result.reason == "outside_conservative_reach_bound"


def test_bounded_failure_at_requested_iteration_cap():
    # Deliberately use a one-update budget on a different pose.
    target = forward_kinematics(HOME + .2)["tcp"]
    result = solve_ik(target[:3, 3], target[:3, :3], restarts=1, max_iterations=1,
                      position_tolerance=1e-8, orientation_tolerance=1e-8)
    assert not result.success and result.q is None
    assert result.iterations == 1
    assert result.reason == "no_pose_within_tolerances"


@pytest.mark.parametrize("kwargs", [
    {"initial_q": [0.] * 7},  # invalid positive elbow joint zero
    {"target_orientation": np.diag([1., 1., -1.])},
    {"base_transform": np.zeros((4, 4))},
    {"frame": "unknown"},
    {"position_tolerance": 0.},
    {"restarts": 0},
    {"seed": -1},
])
def test_bad_inputs_rejected(kwargs):
    with pytest.raises(ValueError):
        solve_ik([.3, .1, .2], **kwargs)


def test_workcell_30_nominal_downward_tcp_goals_with_native_fk():
    backend = MujocoBackend.from_xml_path(
        ROOT / "assets/workcells/assembly_v1.xml", reset_keyframe="panda_home")
    native = PandaNativeModel(backend.model, prefix="panda_")

    def body(name):
        index = mujoco.mj_name2id(backend.model, mujoco.mjtObj.mjOBJ_BODY, name)
        return np.array(backend.data.xpos[index])

    def site(name):
        index = mujoco.mj_name2id(backend.model, mujoco.mjtObj.mjOBJ_SITE, name)
        return np.array(backend.data.site_xpos[index])

    base = np.eye(4)
    base[:3, 3] = body("panda_link0")
    base[:3, :3] = backend.data.xmat[native.link_ids[0]].reshape(3, 3)
    shift = site("target_base") - body("base")
    downward = np.diag([1., -1., -1.])
    source_sites = [
        "grasp_base", "grasp_cover", "grasp_left_block", "grasp_right_block",
        "grasp_insert_1", "grasp_insert_2", "target_base", "target_cover_stage",
        "target_insert_1_stage", "target_insert_2_stage"]
    mounted_target_sites = [
        "target_left_block", "target_right_block", "target_insert_1",
        "target_insert_2", "target_cover_final"]
    prior = None
    start_state = backend.checkpoint()
    for name in source_sites + mounted_target_sites:
        point = site(name)
        if name in mounted_target_sites:
            point += shift
        for lift in (.10, 0.):
            goal = point + np.array([0., 0., lift])
            result = solve_ik(goal, downward, initial_q=prior, base_transform=base,
                              seed=13, position_tolerance=.0003, orientation_tolerance=.005)
            assert result.success, (name, lift, result)
            prior = result.q
            world = base @ native.native_forward_kinematics(result.q)["tcp"]
            assert np.linalg.norm(world[:3, 3] - goal) <= .0003 + 1e-8
            assert rotation_angle(world[:3, :3], downward) <= .005 + 1e-7
    # Native FK was performed on scratch data; no dynamic state or tick changed.
    assert backend.checkpoint() == start_state

def test_joint_margin_constrains_optimization_but_allows_measured_initial_at_physical_limit():
    q = HOME.copy()
    q[3] = LOWER[3]
    target = forward_kinematics(HOME + .1)["tcp"]
    result = solve_ik(target[:3,3], target[:3,:3], initial_q=q, joint_margin_rad=.03,
                      position_tolerance=.0003, orientation_tolerance=.005)
    check_pose(result, target[:3,3], target[:3,:3], tol=.0003, orientation_tol=.005)
    assert np.all(np.asarray(result.q) >= LOWER + .03)
    assert np.all(np.asarray(result.q) <= UPPER - .03)
    with pytest.raises(ValueError):
        solve_ik(target[:3,3], joint_margin_rad=10.)
