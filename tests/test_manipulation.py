"""Actual native contact manipulation, including failed-grasp recovery."""
from dataclasses import replace
from pathlib import Path
import unittest
import numpy as np

from hrc_studio.physics import MujocoBackend
from hrc_studio.robot.manipulation import CoverTransfer, PickPlaceSpec

ROOT=Path(__file__).resolve().parents[1]
ASSET=ROOT/"assets/workcells/assembly_v1.xml"


class ContactManipulationTests(unittest.TestCase):
    def make(self):
        return MujocoBackend.from_xml_path(ASSET,reset_keyframe="panda_home")

    def test_cover_transfer_real_contacts_and_stable_placement(self):
        backend=self.make()
        run=CoverTransfer(backend,seed=11)
        captured=[]
        def observer(state):
            if not captured or captured[-1].stage!=state.stage:
                captured.append(state)
        outcome=run.run(on_step=observer)
        self.assertEqual(outcome.state,"completed",outcome)
        self.assertGreaterEqual(outcome.max_lift_m,.06)
        self.assertLess(outcome.placement_error_m,.010)
        self.assertLess(outcome.placement_angle_rad,np.deg2rad(5))
        self.assertGreaterEqual(outcome.stable_ticks,250)
        self.assertLess(max(outcome.left_normal_n,outcome.right_normal_n),.02)
        lift=next(s for s in captured if s.stage=="lift")
        self.assertGreater(min(lift.left_normal_n,lift.right_normal_n),.1)
        self.assertEqual([s.stage for s in captured],
                         ["approach","descend","close","lift","transport","lower","open","retreat","settle"])
        self.assertEqual(backend.tick,outcome.tick)
        np.testing.assert_allclose(backend.data.xpos[run.object],run.target_pos,atol=.010)

    def test_missing_grasp_recovery_is_open_and_retreat(self):
        backend=self.make()
        spec=replace(PickPlaceSpec(),closing_command=255.)
        run=CoverTransfer(backend,spec,seed=11)
        result=run.run()
        self.assertEqual(result.state,"failed")
        self.assertIn("Missing bilateral physical grasp",result.reason)
        self.assertIn("recovery completed",result.reason)
        self.assertLess(result.max_lift_m,.005)
        self.assertGreater(result.placement_error_m,.20)
        self.assertIn("recovery_retreat",[e.stage for e in run.events])
        self.assertLess(max(result.left_normal_n,result.right_normal_n),.02)
        np.testing.assert_allclose(backend.data.xpos[run.object],run.initial_pos,atol=.001)

    def test_cancel_does_not_advance_clock_or_open_gripper(self):
        backend=self.make()
        run=CoverTransfer(backend)
        run.step()
        tick=backend.tick
        gripper=float(backend.data.ctrl[run.gripper])
        status=run.cancel()
        self.assertEqual(status.state,"cancelled")
        self.assertEqual(tick,backend.tick)
        self.assertEqual(gripper,float(backend.data.ctrl[run.gripper]))
        self.assertEqual(run.step(),status)

    def test_trial_parameter_validation(self):
        for kwargs in ({"lift_height_m":0.},{"closing_command":256.},{"stable_seconds":.2},
                       {"yaw_rad":float("nan")},{"max_seconds":0.}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                PickPlaceSpec(**kwargs)
