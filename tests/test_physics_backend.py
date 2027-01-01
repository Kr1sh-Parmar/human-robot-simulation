"""Physics integration tests; native tests require the declared runtime."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from unittest import TestCase, skipUnless
from unittest.mock import patch
from xml.etree import ElementTree

from hrc_studio.core.codec import from_json, to_json
from hrc_studio.core.contracts import PhysicsBackend
from hrc_studio.physics import (
    MujocoBackend, PhysicsDependencyError, PhysicsStateError, calibration_backend,
)

ROOT = Path(__file__).resolve().parents[1]
HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None
NATIVE_REQUIRED = "MuJoCo native runtime absent; physical acceptance remains unverified"


class AdapterConfigurationTests(TestCase):
    def test_missing_runtime_reports_no_simulated_output(self):
        import builtins
        real_import = builtins.__import__

        def without_engine(name, *args, **kwargs):
            if name == "mujoco":
                raise ImportError("test native dependency failure")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=without_engine):
            with self.assertRaisesRegex(PhysicsDependencyError, "no alternative simulated output"):
                calibration_backend()

    def test_original_calibration_asset_configuration(self):
        path = ROOT / "src/hrc_studio/physics/assets/drop_box.xml"
        root = ElementTree.parse(path).getroot()
        self.assertEqual(root.find("option").attrib["gravity"], "0 0 -9.81")
        self.assertEqual(root.find("option").attrib["timestep"], "0.001")
        body = root.find("worldbody/body")
        self.assertEqual(body.attrib["pos"], "0 0 1.2")
        self.assertEqual(body.find("geom").attrib["mass"], "0.25")


@skipUnless(HAS_MUJOCO, NATIVE_REQUIRED)
class NativePhysicsTests(TestCase):
    def setUp(self):
        self.backend = calibration_backend()

    @staticmethod
    def box(snapshot):
        return next(body for body in snapshot.body_states if body.body_id == "calibration_box")

    def test_native_backend_protocol_and_initial_state(self):
        self.assertIsInstance(self.backend, PhysicsBackend)
        snapshot = self.backend.snapshot()
        self.assertEqual(snapshot.tick, 0)
        self.assertEqual(snapshot.time_ns, 0)
        self.assertEqual(self.backend.dt_ns, 1_000_000)
        self.assertEqual(self.box(snapshot).position_m, (0.0, 0.0, 1.2))
        self.assertEqual(len(snapshot.joint_states[0].position), 7)
        self.assertEqual(len(snapshot.joint_states[0].velocity), 6)

    def test_freefall_and_endpoint_kinematics(self):
        initial = self.box(self.backend.snapshot())
        snapshot = self.backend.step(200)
        body = self.box(snapshot)
        t = snapshot.time_ns / 1e9
        displacement = 1.2 - body.position_m[2]
        expected = 0.5 * 9.81 * t * t
        self.assertLessEqual(abs(displacement - expected) / expected, 0.02)
        self.assertAlmostEqual(body.linear_velocity_mps[2], -9.81 * t, places=8)
        self.assertAlmostEqual(body.position_m[2], snapshot.joint_states[0].position[2], places=10)
        self.assertEqual(initial.position_m[2], 1.2)
        self.assertEqual(len(snapshot.contacts), 0)
        self.assertEqual(snapshot.tick, 200)

    def test_contact_rest_and_normal_force(self):
        snapshot = self.backend.step(2000)
        body = self.box(snapshot)
        self.assertAlmostEqual(body.position_m[2], 0.05, delta=0.003)
        self.assertLess(abs(body.linear_velocity_mps[2]), 0.01)
        contacts = [c for c in snapshot.contacts if "calibration_box" in {c.body_a, c.body_b}]
        self.assertTrue(contacts)
        self.assertTrue(any(c.normal_force_n is not None and c.normal_force_n > 0 for c in contacts))
        normal = sum(c.normal_force_n or 0 for c in contacts)
        self.assertAlmostEqual(normal, 0.25 * 9.81, delta=0.15)

    def test_batching_snapshot_roundtrip_and_reset(self):
        initial = self.backend.snapshot()
        expected = self.backend.step(100)
        self.assertEqual(from_json(to_json(expected)), expected)
        self.assertEqual(self.backend.reset(), initial)
        for _ in range(100):
            actual = self.backend.step()
        self.assertEqual(actual, expected)

    def test_native_checkpoint_reproducible_before_and_after_contact(self):
        for start in (100, 800):
            self.backend.reset()
            self.backend.step(start)
            checkpoint = self.backend.checkpoint()
            before = self.backend.snapshot()
            expected = self.backend.step(50)
            restored = self.backend.restore(checkpoint)
            self.assertEqual(restored.tick, before.tick)
            self.assertEqual(restored.time_ns, before.time_ns)
            self.assertEqual(restored.joint_states, before.joint_states)
            actual = self.backend.step(50)
            for a, b in zip(actual.joint_states, expected.joint_states, strict=True):
                for av, bv in zip(a.position + a.velocity, b.position + b.velocity, strict=True):
                    self.assertAlmostEqual(av, bv, delta=1e-10)
        with self.assertRaises(ValueError):
            calibration_backend().restore(checkpoint)

    def test_reject_invalid_ticks_clock_changes_and_control_size(self):
        for command in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                self.backend.step(command)
        with self.assertRaises(ValueError):
            self.backend.set_controls([0.0])
        self.backend.data.time = 1.0
        with self.assertRaises(PhysicsStateError):
            self.backend.step()
        self.assertEqual(self.backend.reset().tick, 0)
        self.backend.model.opt.timestep *= 2
        with self.assertRaises(PhysicsStateError):
            self.backend.step()

    def test_licensed_panda_scene_loads_holds_home_for_one_step(self):
        path = ROOT / "assets/robots/franka_emika_panda/scene.xml"
        backend = MujocoBackend.from_xml_path(path, reset_keyframe="home")
        initial = backend.snapshot()
        self.assertEqual(backend.model.nq, 9)
        self.assertEqual(backend.model.nv, 9)
        self.assertEqual(backend.model.nu, 8)
        self.assertEqual(len(initial.joint_states), 9)
        controls = tuple(backend.data.ctrl)
        backend.set_controls(controls)
        with self.assertRaises(ValueError):
            backend.set_controls([99999.0] * 8)
        stepped = backend.step()
        self.assertEqual(stepped.tick, 1)
        self.assertEqual(stepped.time_ns, backend.dt_ns)
        self.assertTrue(all(math.isfinite(x) for state in stepped.joint_states
                            for x in state.position + state.velocity))
        self.assertLess(max(abs(a.position[0] - b.position[0])
                            for a, b in zip(initial.joint_states, stepped.joint_states, strict=True)),
                        0.01)
