"""End-to-end entry-point contracts across the physical core, CLI and desktop."""
from __future__ import annotations

from contextlib import redirect_stdout, redirect_stderr
import importlib.util
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hrc_studio.cli import main
from hrc_studio.config import load_config, parse_config, save_config
from hrc_studio.session import PhysicsSession, create_session

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
NATIVE_DEPS = all(importlib.util.find_spec(name) is not None for name in ("PySide6", "mujoco", "numpy"))


class CollaborationEntryPointTests(unittest.TestCase):
    def test_presets_and_factory_dispatch(self):
        from hrc_studio.collaboration import CollaborationSession
        standard = load_config(CONFIGS / "assembly_collaboration_demo.json")
        baseline = load_config(CONFIGS / "assembly_collaboration_sequential.json")
        self.assertEqual(standard.scene_id, baseline.scene_id)
        self.assertNotEqual(standard.fingerprint, baseline.fingerprint)
        self.assertFalse(baseline.scene_parameters["parallel"])
        self.assertIsInstance(create_session(standard), CollaborationSession)
        self.assertIsInstance(create_session(baseline), CollaborationSession)
        foundation = load_config(CONFIGS / "foundation.json")
        self.assertIsInstance(create_session(foundation), PhysicsSession)

    def test_cli_trace_matches_real_session(self):
        cfg = load_config(CONFIGS / "assembly_collaboration_demo.json")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(["run", str(CONFIGS / "assembly_collaboration_demo.json"),
                             "--steps", "325", "--sample-every", "107", "--trace", str(path)])
            self.assertEqual(code, 0, stderr.getvalue())
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            manifest, *states = rows
            self.assertEqual(manifest["config_sha256"], cfg.fingerprint)
            self.assertEqual(manifest["config"], cfg.to_dict())
            self.assertEqual([row["tick"] for row in states], [0, 107, 214, 321, 325])
            self.assertTrue(all("collaboration" in row for row in states))
            for row in states:
                self.assertAlmostEqual(row["physics_time_s"], row["tick"] * cfg.timestep_ns / 1e9, places=10)
            self.assertNotEqual(states[0]["qpos"], states[-1]["qpos"])
            self.assertGreater(states[-1]["collaboration"]["decision_count"], 0)
            result = json.loads(stdout.getvalue())
            self.assertEqual(result["kind"], "collaboration_run")
            self.assertEqual(result["state"], states[-1])
            session = create_session(cfg)
            for _ in range(325):
                session.advance()
            self.assertEqual(json.loads(json.dumps(session.record())), states[-1])
            self.assertEqual(json.loads(json.dumps(session.reset())), states[0])


@unittest.skipUnless(NATIVE_DEPS, "native Qt/MuJoCo dependencies not installed")
class CollaborationDesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_open_collaboration_step_reset_save_and_switch_back(self):
        from hrc_studio.ui.window import StudioWindow
        foundation = load_config(CONFIGS / "foundation.json")
        window = StudioWindow(create_session(foundation))
        try:
            window.show()
            self.app.processEvents()
            self.assertTrue(window.collaboration_summary.isHidden())
            raw = load_config(CONFIGS / "assembly_collaboration_demo.json").to_dict()
            raw["physics"]["max_steps"] = 20
            cfg = parse_config(raw)
            with TemporaryDirectory() as directory:
                project = Path(directory) / "project.json"
                save_config(cfg, project)
                self.assertTrue(window.open_project(project), window.last_error)
                self.assertFalse(window.collaboration_summary.isHidden())
                self.assertIn("Collaboration:", window.collaboration_summary.text())
                oracle = create_session(cfg)
                self.assertEqual(window.last_record, oracle.record())
                self.assertTrue(window.advance_steps(7), window.last_error)
                self.assertEqual(window.last_record, oracle.advance(7))
                self.assertTrue(window.advance_steps(20), window.last_error)
                self.assertEqual(window.last_record, oracle.advance(20))
                self.assertTrue(oracle.finished)
                self.assertEqual(window.session.tick, 20)
                self.assertFalse(window.running)
                self.assertFalse(window.start_button.isEnabled())
                self.assertEqual(json.loads(window.state.toPlainText()), window.last_record)
                self.assertTrue(window.reset(), window.last_error)
                self.assertEqual(window.last_record, oracle.reset())
                saved = Path(directory) / "saved.json"
                self.assertTrue(window.save_project(saved), window.last_error)
                self.assertEqual(load_config(saved), cfg)
            self.assertTrue(window.open_project(CONFIGS / "foundation.json"), window.last_error)
            self.assertTrue(window.collaboration_summary.isHidden())
        finally:
            window.close()
            self.app.processEvents()

    def test_desktop_shows_actual_decision_and_concurrent_stages(self):
        from hrc_studio.ui.window import StudioWindow
        cfg = load_config(CONFIGS / "assembly_collaboration_demo.json")
        window = StudioWindow(create_session(cfg))
        try:
            window.show()
            self.app.processEvents()
            self.assertTrue(window.advance_steps(325), window.last_error)
            self.assertGreater(window.last_record["collaboration"]["decision_count"], 0)
            summary = window.collaboration_summary.text()
            self.assertIn("Decision:", summary)
            self.assertIn("Leader", summary)
            self.assertIn("Executor", summary)
            self.assertIn("Concurrent motion:", summary)
            self.assertEqual(json.loads(window.state.toPlainText()), json.loads(json.dumps(window.last_record)))
            if window.viewport.ready:
                self.assertGreater(window.viewport.frame_count, 1)
        finally:
            window.close()
            self.app.processEvents()
