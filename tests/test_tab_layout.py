"""Native checks for the versioned reachable tab-source layout."""
from pathlib import Path

import mujoco as mj
import numpy as np

from hrc_studio.human.motion import HumanMotion
from hrc_studio.physics import MujocoBackend
from hrc_studio.task.safety import SafetySupervisor


ASSETS = Path(__file__).resolve().parents[1] / "assets/workcells"
TAB_POS = {"tab_1": (.20, -.30, .9175), "tab_2": (.26, -.30, .9175)}
ORIGINAL_SUPPORTS = {
    "base": "base_source", "cover": "cover_source",
    "left_block": "part_tray", "right_block": "part_tray",
    "insert_1": "part_tray", "insert_2": "part_tray",
}


def _backend(version):
    return MujocoBackend.from_xml_path(
        ASSETS / f"assembly_human_v{version}.xml", reset_keyframe="panda_home"
    )


def _pos(backend, name):
    return backend.data.xpos[backend.model.body(name).id].copy()


def _supports(backend, part):
    m, d = backend.model, backend.data
    body = m.body(part).id
    forces = {}
    for i in range(d.ncon):
        contact = d.contact[i]
        a, b = m.geom_bodyid[contact.geom1], m.geom_bodyid[contact.geom2]
        if body not in (a, b):
            continue
        support = m.body(int(b if a == body else a)).name
        force = np.zeros(6)
        mj.mj_contactForce(m, d, i, force)
        forces[support] = forces.get(support, 0.) + float(force[0])
    return forces


def test_only_tab_y_translation_changes_initial_native_layout():
    versions = [_backend(1), _backend(2)]
    a, b = [v.model for v in versions]
    for property in ("nq", "nv", "nbody", "ngeom", "nsite", "nu", "neq", "nkey"):
        assert getattr(a, property) == getattr(b, property)
    for field in ("body_mass", "body_inertia", "body_parentid", "geom_type",
                  "geom_bodyid", "geom_pos", "geom_size", "site_pos", "site_bodyid",
                  "eq_data", "eq_active0", "key_ctrl", "key_qvel", "key_mpos", "key_mquat"):
        assert np.array_equal(getattr(a, field), getattr(b, field)), field
    assert a.key(0).name == b.key(0).name == "panda_home"
    assert np.array_equal(versions[0].data.ctrl, versions[1].data.ctrl)
    expected = versions[0].data.qpos.copy()
    for part, position in TAB_POS.items():
        i = b.joint(part + "_free").qposadr[0]
        expected[i:i+3] = position
    np.testing.assert_array_equal(expected, versions[1].data.qpos)
    np.testing.assert_array_equal(expected, b.key_qpos[0])
    for part, position in TAB_POS.items():
        np.testing.assert_array_equal(_pos(versions[1], part), position)
    versions[1].step(2)
    versions[1].reset()
    np.testing.assert_array_equal(expected, versions[1].data.qpos)
    assert np.array_equal(versions[0].data.eq_active, versions[1].data.eq_active)
    assert versions[1].tick == 0


def test_tab_support_and_collision_checked_reach_in_v2_not_v1():
    a, b = _backend(1), _backend(2)
    safety = SafetySupervisor(b)
    # Verify both real tab bodies and all existing kit parts after settling.
    for _ in range(25):
        a.step(10)
        b.step(10)
        reading = safety.observe()
        assert reading.permit_motion
        assert reading.human_robot_distance_m >= .20
    old_human, new_human = HumanMotion(a), HumanMotion(b)
    for part, position in TAB_POS.items():
        np.testing.assert_allclose(_pos(b, part), position, atol=1e-5)
        assert set(_supports(b, part)) == {"handover_pad"}
        np.testing.assert_allclose(_supports(b, part)["handover_pad"], .015*9.81, rtol=.02)
        old = old_human.solve(old_human.grasp_target(part))
        assert not old.success and old.reason == "reach_or_joint_limits"
        new = new_human.solve(new_human.grasp_target(part))
        assert new.success, new
        shoulder, elbow, wrist = map(np.array, (new.shoulder, new.elbow, new.wrist))
        np.testing.assert_allclose(np.linalg.norm(elbow-shoulder), .32, atol=1e-9)
        np.testing.assert_allclose(np.linalg.norm(wrist-elbow), .35, atol=1e-9)
        assert np.linalg.norm(wrist-shoulder) < .67
    for part, support in ORIGINAL_SUPPORTS.items():
        np.testing.assert_allclose(_pos(a, part), _pos(b, part), atol=1e-11)
        assert set(_supports(a, part)) == set(_supports(b, part)) == {support}
        assert _supports(b, part)[support] > 0
