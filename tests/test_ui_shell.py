"""Real native shell smoke tests using the shared MuJoCo session."""
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hrc_studio.config import load_config, parse_config, save_config
from hrc_studio.session import PhysicsSession

ROOT = Path(__file__).resolve().parents[1]
NATIVE_DEPS = all(importlib.util.find_spec(name) is not None for name in ("PySide6", "mujoco", "numpy"))


@unittest.skipUnless(NATIVE_DEPS, "native Qt/MuJoCo dependencies not installed")
class StudioShellTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The outer Qt window is painted offscreen; MuJoCo still renders the
        # actual physical scene through the configured OpenGL backend.
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from hrc_studio.ui.window import StudioWindow
        self.config = load_config(ROOT / "configs" / "foundation.json")
        self.window = StudioWindow(PhysicsSession(self.config))
        self.window.show()
        self.app.processEvents()

    def tearDown(self):
        self.window.close()
        self.app.processEvents()

    def test_single_step_matches_headless_and_reset(self):
        from PySide6.QtTest import QTest
        from PySide6.QtCore import Qt
        headless = PhysicsSession(self.config)
        initial = headless.record()
        self.assertEqual(self.window.last_record, initial)
        QTest.mouseClick(self.window.step_button, Qt.MouseButton.LeftButton)
        self.assertEqual(self.window.session.tick, 1)
        self.assertEqual(self.window.last_record, headless.advance())
        self.assertEqual(json.loads(self.window.state.toPlainText()), self.window.last_record)
        QTest.mouseClick(self.window.reset_button, Qt.MouseButton.LeftButton)
        self.assertEqual(self.window.session.tick, 0)
        self.assertEqual(self.window.last_record, initial)

    def test_start_pause_and_step_budget(self):
        from PySide6.QtTest import QTest
        from PySide6.QtCore import Qt
        QTest.mouseClick(self.window.start_button, Qt.MouseButton.LeftButton)
        self.assertTrue(self.window.running)
        self.assertFalse(self.window.step_button.isEnabled())
        # Drive a timer callback explicitly for repeatable tick comparison.
        self.window._frame()
        self.assertGreater(self.window.session.tick, 0)
        ticks = self.window.session.tick
        headless = PhysicsSession(self.config)
        self.assertEqual(headless.advance(ticks), self.window.last_record)
        QTest.mouseClick(self.window.pause_button, Qt.MouseButton.LeftButton)
        self.assertFalse(self.window.running)
        self.window._frame()
        self.assertEqual(self.window.session.tick, ticks)
        self.assertTrue(self.window.step_button.isEnabled())

    def test_project_open_save_and_invalid_file_preserves_session(self):
        with TemporaryDirectory() as directory:
            p = Path(directory)
            invalid = p / "invalid.json"
            invalid.write_text('{"bad": true}', encoding="utf-8")
            self.window.single_step()
            previous = self.window.last_record
            self.assertFalse(self.window.open_project(invalid))
            self.assertIn("Open project failed", self.window.last_error)
            self.assertEqual(self.window.last_record, previous)
            raw = self.config.to_dict()
            raw["name"] = "Alternative foundation test"
            raw["seed"] = 101
            cfg = parse_config(raw)
            input_path = p / "input.json"
            save_config(cfg, input_path)
            self.assertTrue(self.window.open_project(input_path))
            self.assertEqual(self.window.session.config.fingerprint, cfg.fingerprint)
            self.assertEqual(self.window.session.tick, 0)
            self.assertIn(cfg.name, self.window.windowTitle())
            output_path = p / "output.json"
            self.assertTrue(self.window.save_project(output_path))
            self.assertEqual(load_config(output_path), cfg)

    def test_step_limit_stops_timer(self):
        raw = self.config.to_dict()
        raw["physics"]["max_steps"] = 3
        with TemporaryDirectory() as directory:
            path = Path(directory) / "short.json"
            save_config(parse_config(raw), path)
            self.assertTrue(self.window.open_project(path))
            self.window.start()
            self.assertTrue(self.window.advance_steps(20))
            self.assertEqual(self.window.session.tick, 3)
            self.assertFalse(self.window.running)
            self.assertFalse(self.window.start_button.isEnabled())
            self.assertFalse(self.window.step_button.isEnabled())
            self.assertTrue(self.window.reset())
            self.assertTrue(self.window.start_button.isEnabled())

    def test_actual_rendered_pixels_change_with_physical_state(self):
        view = self.window.viewport
        if not view.ready:
            self.assertTrue(view.error)
            self.skipTest(f"native OpenGL unavailable: {view.error}")
        self.assertGreater(view.frame_count, 0)
        before = view._original.toImage()
        self.assertFalse(before.isNull())
        self.assertGreater(before.width(), 0)
        before_pixels = bytes(before.bits())
        initial_positions = self.window.last_record["body_positions"]
        frame_count = view.frame_count
        self.assertTrue(self.window.advance_steps(350))
        self.assertNotEqual(initial_positions, self.window.last_record["body_positions"])
        self.assertGreater(view.frame_count, frame_count)
        after = view._original.toImage()
        after_pixels = bytes(after.bits())
        self.assertNotEqual(before_pixels, after_pixels, "actual physical motion should change the render")


if __name__ == "__main__":
    unittest.main()

