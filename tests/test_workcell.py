"""Design verification for the actual, attached Panda assembly workcell.

The preassembled fixture test seeds an explicit geometry-only reference state;
it does not implement or credit a robot/human manipulation task.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest import TestCase, skipUnless

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "assets" / "workcells" / "assembly_v1.xml"
PARTS = {
    "base": .20, "cover": .12,
    "left_block": .06, "right_block": .06,
    "tab_1": .015, "tab_2": .015,
    "insert_1": .012, "insert_2": .012,
}
HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None


@skipUnless(HAS_MUJOCO, "Native MuJoCo unavailable: workcell acceptance unverified")
class WorkcellTests(TestCase):
    @classmethod
    def setUpClass(cls):
        import mujoco as mj
        import numpy as np
        cls.mj = mj
        cls.np = np
        cls.model = mj.MjModel.from_xml_path(str(SCENE))
        cls.key = mj.mj_name2id(cls.model, mj.mjtObj.mjOBJ_KEY, "panda_home")

    def setUp(self):
        self.data = self.mj.MjData(self.model)
        self.assertGreaterEqual(self.key, 0)
        self.mj.mj_resetDataKeyframe(self.model, self.data, self.key)
        self.mj.mj_forward(self.model, self.data)

    def _id(self, kind, name):
        index = self.mj.mj_name2id(self.model, kind, name)
        self.assertGreaterEqual(index, 0, f"missing model object {name}")
        return index

    def _body(self, name):
        return self._id(self.mj.mjtObj.mjOBJ_BODY, name)

    def _joint(self, name):
        return self._id(self.mj.mjtObj.mjOBJ_JOINT, name)

    def _site(self, name):
        return self._id(self.mj.mjtObj.mjOBJ_SITE, name)

    def _free_pose(self, name):
        index = self._joint(name + "_free")
        address = self.model.jnt_qposadr[index]
        return self.data.qpos[address:address + 7]

    def _max_penetration(self):
        return max((max(-float(contact.dist), 0) for contact in self.data.contact), default=0.0)

    def test_compiled_workcell_and_panda_home(self):
        self.assertAlmostEqual(self.model.opt.timestep, .002)
        self.np.testing.assert_allclose(self.model.opt.gravity, [0, 0, -9.81])
        self.assertEqual(self.model.nu, 8)
        self.assertEqual(self.model.nq, 9 + 8 * 7)
        mount = self._body("robot_mount")
        self.np.testing.assert_allclose(self.data.xpos[mount], [-.48, .18, .90], atol=1e-12)
        for i in range(1, 8):
            j = self._joint("panda_joint" + str(i))
            q = self.data.qpos[self.model.jnt_qposadr[j]]
            low, high = self.model.jnt_range[j]
            self.assertLessEqual(low, q)
            self.assertLessEqual(q, high)
        self._body("panda_left_finger")
        self._body("panda_right_finger")

    def test_physical_parts_mass_inertia_and_free_joints(self):
        for name, expected_mass in PARTS.items():
            with self.subTest(part=name):
                b = self._body(name)
                j = self._joint(name + "_free")
                self.assertEqual(self.model.jnt_type[j], self.mj.mjtJoint.mjJNT_FREE)
                self.assertAlmostEqual(self.model.body_mass[b], expected_mass, places=8)
                self.assertTrue(self.np.all(self.model.body_inertia[b] > 0))
                self.assertTrue(self.np.isfinite(self.model.body_inertia[b]).all())
                self._site("grasp_" + name)

    def test_fixture_geometry_and_target_sites(self):
        obj = self.mj.mjtObj
        worktop = self._id(obj.mjOBJ_GEOM, "worktop")
        self.np.testing.assert_allclose(self.model.geom_size[worktop], [.72, .44, .03])
        self.assertAlmostEqual(self.data.geom_xpos[worktop, 2] + self.model.geom_size[worktop, 2], .90)
        self.np.testing.assert_allclose(self.data.site_xpos[self._site("target_base")], [0, -.18, .919])
        self.np.testing.assert_allclose(self.data.site_xpos[self._site("target_cover_stage")], [.02, .05, .916])
        for name in ("target_left_block", "target_right_block", "target_tab_1", "target_tab_2",
                     "target_insert_1", "target_insert_2", "target_cover_final"):
            self.assertEqual(self.model.site_bodyid[self._site(name)], self._body("base"))
        for name in ("target_insert_1_stage", "target_insert_2_stage"):
            self.assertEqual(self.model.site_bodyid[self._site(name)], self._body("cover_jig"))

    def test_initial_fixture_no_interpenetration(self):
        self.assertLessEqual(self._max_penetration(), 1e-5)
        self.assertTrue(self.np.isfinite(self.data.qpos).all())
        # Initial parts all rest on actual source/fixture physical surfaces.
        self.assertGreaterEqual(self.data.ncon, len(PARTS))

    def test_seeded_home_stays_stable(self):
        positions = {name: self._free_pose(name)[:3].copy() for name in PARTS}
        for _ in range(500):
            self.mj.mj_step(self.model, self.data)
        self.assertTrue(self.np.isfinite(self.data.qpos).all())
        self.assertAlmostEqual(self.data.time, 1.0, places=9)
        for name, initial in positions.items():
            with self.subTest(part=name):
                drift = self.np.linalg.norm(self._free_pose(name)[:3] - initial)
                self.assertLessEqual(drift, .002)
                j = self._joint(name + "_free")
                address = self.model.jnt_dofadr[j]
                self.assertLessEqual(self.np.linalg.norm(self.data.qvel[address:address+3]), .02)
        self.assertLessEqual(self._max_penetration(), .002)

    def test_preassembled_reference_geometry_fits_and_rests(self):
        # Prepare fixed reference fixture state for geometric verification only.
        # Production task execution must use a physical motion controller.
        self._free_pose("base")[:] = [0, -.18, .919, 1, 0, 0, 0]
        self.mj.mj_forward(self.model, self.data)
        target_by_part = {
            "left_block": "target_left_block", "right_block": "target_right_block",
            "tab_1": "target_tab_1", "tab_2": "target_tab_2",
            "insert_1": "target_insert_1", "insert_2": "target_insert_2",
            "cover": "target_cover_final",
        }
        expected = {"base": self._free_pose("base")[:3].copy()}
        for name, target in target_by_part.items():
            position = self.data.site_xpos[self._site(target)].copy()
            self._free_pose(name)[:] = [*position, 1, 0, 0, 0]
            expected[name] = position
        self.mj.mj_forward(self.model, self.data)
        self.assertLessEqual(self._max_penetration(), 1e-5)
        for _ in range(500):
            self.mj.mj_step(self.model, self.data)
        for name, target in expected.items():
            with self.subTest(part=name):
                self.assertLessEqual(self.np.linalg.norm(self._free_pose(name)[:3]-target), .002)
        self.assertLessEqual(self._max_penetration(), .002)

    def test_shared_adapter_advances_same_workcell(self):
        from hrc_studio.physics import MujocoBackend
        backend = MujocoBackend.from_xml_path(SCENE, reset_keyframe="panda_home")
        initial = backend.snapshot()
        result = backend.step(5)
        self.assertEqual(backend.dt_ns, 2_000_000)
        self.assertEqual(initial.tick, 0)
        self.assertEqual(result.tick, 5)
        self.assertEqual(result.time_ns, 10_000_000)
        self.assertTrue(PARTS.keys() <= {body.body_id for body in result.body_states})
