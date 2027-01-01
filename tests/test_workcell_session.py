import os
import unittest
from pathlib import Path
from hrc_studio.config import load_config
from hrc_studio.session import PhysicsSession

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class WorkcellSessionTests(unittest.TestCase):
    def test_scene_variants_and_reset(self):
        regular=PhysicsSession(load_config(CONFIGS / "assembly_v1.json"))
        variant=PhysicsSession(load_config(CONFIGS / "assembly_obstacle_v1.json"))
        self.assertEqual(regular.backend.model.nu, 8)
        self.assertEqual(variant.backend.model.nbody, regular.backend.model.nbody + 1)
        initial=variant.record()
        result=variant.advance(1000)
        self.assertEqual(result["tick"],1000)
        self.assertEqual(result["time_s"],2.0)
        self.assertEqual(variant.reset(), initial)

    def test_real_workcell_rendered_and_headless_parity(self):
        os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
        from PySide6.QtWidgets import QApplication
        from hrc_studio.ui.window import StudioWindow
        app=QApplication.instance() or QApplication([])
        config=load_config(CONFIGS / "assembly_v1.json")
        headless=PhysicsSession(config)
        rendered=PhysicsSession(config)
        win=StudioWindow(rendered,CONFIGS / "assembly_v1.json")
        try:
            win.show()
            app.processEvents()
            self.assertTrue(win.viewport.ready,win.viewport.error)
            headless.advance(1000)
            for _ in range(10):
                rendered.advance(100)
                self.assertTrue(win.viewport.render_frame(),win.viewport.error)
            self.assertEqual(headless.record(),rendered.record())
        finally:
            win.close()
            app.processEvents()
