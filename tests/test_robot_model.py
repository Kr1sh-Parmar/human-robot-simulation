"""Independent manufacturer-reference Panda FER model verification."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import re
from unittest import TestCase, skipUnless
import xml.etree.ElementTree as ET

import numpy as np

from hrc_studio.robot import (
    FER_LIMITS, PandaNativeModel, arm_jacobian, comparison_poses, forward_kinematics,
)
from hrc_studio.robot.panda import (
    FLANGE_TRANSLATION_M, HAND_YAW_RAD, ORIGINS_ROLL_RAD, ORIGINS_XYZ_M,
)

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "validation/references/franka_ros_35e1f65"
NATIVE_AVAILABLE = importlib.util.find_spec("mujoco") is not None
POSES = comparison_poses()


class IndependentReferenceTests(TestCase):
    def test_reference_joint_origins_axes_and_flange(self):
        root = ET.parse(REFERENCE / "franka_arm.xacro").getroot()
        joints = {j.attrib["name"]: j for j in root.iter("joint")}
        roll_text = ("0", "${-pi/2}", "${pi/2}", "${pi/2}",
                     "${-pi/2}", "${pi/2}", "${pi/2}")
        angle_map = {"0": 0., "${-pi/2}": -math.pi/2, "${pi/2}": math.pi/2}
        for i, (xyz, roll, rpy_text) in enumerate(zip(
            ORIGINS_XYZ_M, ORIGINS_ROLL_RAD, roll_text, strict=True), 1):
            j = joints["${arm_id}_joint" + str(i)]
            self.assertEqual(j.attrib["type"], "revolute")
            self.assertEqual(tuple(map(float, j.find("origin").attrib["xyz"].split())), xyz)
            self.assertEqual(j.find("origin").attrib["rpy"], rpy_text + " 0 0")
            self.assertEqual(roll, angle_map[rpy_text])
            self.assertEqual(j.find("axis").attrib["xyz"], "0 0 1")
        flange = joints["${arm_id}_joint8"]
        self.assertEqual(flange.attrib["type"], "fixed")
        self.assertEqual(tuple(map(float, flange.find("origin").attrib["xyz"].split())),
                         FLANGE_TRANSLATION_M)
        hand = ET.parse(REFERENCE / "franka_robot.xacro").getroot()
        namespace = "{http://www.ros.org/wiki/xacro}"
        hand_macro = hand.find(f".//{namespace}franka_hand")
        self.assertEqual(hand_macro.attrib["rpy"], "0 0 ${-pi/4}")
        self.assertEqual(HAND_YAW_RAD, -math.pi/4)

    def test_reference_fer_joint_limits(self):
        raw = (REFERENCE / "joint_limits.yaml").read_text(encoding="utf-8")
        blocks = re.split(r"(?m)^joint[1-7]:\s*", raw)[1:]
        self.assertEqual(len(blocks), 7)
        for block, limit in zip(blocks, FER_LIMITS, strict=True):
            values = {key: float(value) for key, value in
                      re.findall(r"(lower|upper|velocity|effort):\s*(-?[0-9.]+)", block)}
            self.assertEqual(values, {
                "lower": limit.lower_rad, "upper": limit.upper_rad,
                "velocity": limit.velocity_rad_s, "effort": limit.torque_nm,
            })

    def test_reference_pose_sampling_and_orthonormality(self):
        self.assertEqual(len(POSES), 20)
        for q in POSES:
            for angle, limit in zip(q, FER_LIMITS, strict=True):
                self.assertGreater(angle, limit.lower_rad)
                self.assertLess(angle, limit.upper_rad)
            self.assertGreater(np.linalg.svd(arm_jacobian(q), compute_uv=False)[-1], 0.02)
            for t in forward_kinematics(q).values():
                np.testing.assert_allclose(t[:3, :3].T @ t[:3, :3], np.eye(3),
                                           atol=1e-12, rtol=0)
                self.assertAlmostEqual(np.linalg.det(t[:3, :3]), 1, places=12)
        expected = comparison_poses()
        for a, b in zip(POSES, expected, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_arm_jacobian_central_difference(self):
        # Independent finite-difference validation of the analytical linear
        # velocity columns. No engine call in this test.
        delta = 1e-6
        for q in POSES:
            j = arm_jacobian(q)
            for i in range(7):
                dq = np.zeros(7)
                dq[i] = delta
                numerical = (forward_kinematics(q + dq)["hand"][:3, 3] -
                             forward_kinematics(q - dq)["hand"][:3, 3]) / (2*delta)
                np.testing.assert_allclose(j[:3, i], numerical, atol=1e-9, rtol=0)


@skipUnless(NATIVE_AVAILABLE, "Native engine unavailable; robot acceptance not verified")
class NativePandaTests(TestCase):
    @classmethod
    def setUpClass(cls):
        import mujoco
        cls.mj = mujoco
        cls.model = mujoco.MjModel.from_xml_path(str(
            ROOT / "assets/robots/franka_emika_panda/scene.xml"))
        cls.inspector = PandaNativeModel(cls.model)

    def test_native_structure(self):
        self.assertEqual(self.model.nq, 9)
        self.assertEqual(self.model.nv, 9)
        self.assertEqual(self.model.nu, 8)
        self.assertEqual(len(self.inspector.arm_joint_ids), 7)
        self.assertEqual(len(self.inspector.finger_joint_ids), 2)
        self.assertEqual(len(self.inspector.arm_actuator_ids), 7)
        self.assertEqual(len(self.inspector.arm_dof_indices), 7)
        self.assertEqual(len(self.inspector.arm_qpos_indices), 7)

    def test_fk_twenty_non_singular_poses(self):
        for n, q in enumerate(POSES, 1):
            with self.subTest(pose=n):
                reference = forward_kinematics(q)
                actual = self.inspector.native_forward_kinematics(q)
                self.assertEqual(set(reference), set(actual))
                for name in reference:
                    np.testing.assert_allclose(actual[name][:3, 3], reference[name][:3, 3],
                                               rtol=0, atol=1e-8, err_msg=name)
                    np.testing.assert_allclose(actual[name][:3, :3], reference[name][:3, :3],
                                               rtol=0, atol=1e-7, err_msg=name)

    def test_native_geometric_jacobian_twenty_poses(self):
        d = self.mj.MjData(self.model)
        for q in POSES:
            self.mj.mj_resetData(self.model, d)
            d.qpos[list(self.inspector.arm_qpos_indices)] = q
            self.mj.mj_kinematics(self.model, d)
            self.mj.mj_comPos(self.model, d)
            jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
            self.mj.mj_jacBody(self.model, d, jp, jr, self.inspector.hand_body_id)
            jac = np.vstack([jp, jr])[:, self.inspector.arm_dof_indices]
            np.testing.assert_allclose(jac, arm_jacobian(q), rtol=0, atol=1e-8)

    def test_native_validation_rejects_wrong_prefix_and_pose(self):
        with self.assertRaises(ValueError):
            PandaNativeModel(self.model, prefix="missing_")
        with self.assertRaises(ValueError):
            self.inspector.native_forward_kinematics([0.]*7)
        with self.assertRaises(ValueError):
            self.inspector.native_forward_kinematics([0.]*6+[float("nan")])

    def test_assembly_mounted_panda_prefix_and_fk(self):
        model = self.mj.MjModel.from_xml_path(str(ROOT / "assets/workcells/assembly_v1.xml"))
        mounted = PandaNativeModel(model, prefix="panda_")
        for q in POSES:
            a, b = self.inspector.native_forward_kinematics(q), mounted.native_forward_kinematics(q)
            for name in a:
                np.testing.assert_allclose(a[name], b[name], rtol=0, atol=1e-10)
