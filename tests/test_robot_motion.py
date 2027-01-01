from pathlib import Path
from unittest import TestCase
import numpy as np
import mujoco

from hrc_studio.physics import MujocoBackend
from hrc_studio.robot.motion import (
    JointPlanner, JointTrajectory, MotionController, MotionPlanningError, VEL, ACC, LOW, HIGH
)

ROOT = Path(__file__).resolve().parents[1]
DETOUR_GOAL = np.array([-1.2926208576378904, 1.6628, .846900793903477, -2.9718,
                       1.8024760874598682, 2.128746106815968, -.809834198984588])
OBSTACLE_GOAL = np.array([.022363646622892475, 1.0116092192398147, -.1746594405119084,
                          -1.2090325179002146, -1.0747418543993141, 3.224945111908501, 2.710435760709408])


def backend(obstacle=False):
    name = "assembly_obstacle_v1.xml" if obstacle else "assembly_v1.xml"
    return MujocoBackend.from_xml_path(ROOT / "assets/workcells" / name, reset_keyframe="panda_home")


class RobotMotionTests(TestCase):
    def test_sampled_collision_plan_does_not_modify_physics(self):
        b = backend()
        p = JointPlanner(b)
        before = b.checkpoint()
        goal = p.checker.current_q + [.25,.15,.05,.10,.05,-.10,.10]
        trajectory = p.plan(goal)
        self.assertEqual(trajectory.strategy, "direct")
        self.assertEqual(before, b.checkpoint())
        np.testing.assert_allclose(trajectory.sample(0)[0], trajectory.start)
        np.testing.assert_allclose(trajectory.sample(trajectory.total_ticks)[0], trajectory.goal)
        for tick in range(trajectory.total_ticks+1):
            q,v,a = trajectory.sample(tick)
            self.assertTrue(np.all(LOW <= q) and np.all(q <= HIGH))
            self.assertTrue(np.all(np.abs(v) <= VEL*p.speed_scale + 1e-12))
            self.assertTrue(np.all(np.abs(a) <= ACC*p.acceleration_scale + 1e-12))

    def test_contact_obstacle_changes_goal_feasibility(self):
        clear, blocked = JointPlanner(backend()), JointPlanner(backend(True))
        self.assertFalse(clear.check_configuration(OBSTACLE_GOAL))
        hits = blocked.check_configuration(OBSTACLE_GOAL)
        self.assertTrue(any("test_obstacle" in (x.body_a,x.body_b) for x in hits))
        with self.assertRaisesRegex(MotionPlanningError,"target collides"):
            blocked.plan(OBSTACLE_GOAL)
        with self.assertRaisesRegex(MotionPlanningError,"outside FER"):
            blocked.plan([10.]*7)
        near_limit = clear.checker.current_q.copy()
        near_limit[3] = LOW[3] + .001
        with self.assertRaisesRegex(MotionPlanningError,"servo headroom"):
            clear.plan(near_limit)

    def test_bounded_detour_is_deterministic_and_rechecked(self):
        b = backend(True)
        p = JointPlanner(b)
        start = p.checker.current_q
        self.assertFalse(p.check_configuration(DETOUR_GOAL))
        self.assertTrue(p._edge(start,DETOUR_GOAL))
        p = JointPlanner(b)
        t = p.plan(DETOUR_GOAL, seed=13)
        self.assertEqual(t.strategy,"detour")
        self.assertEqual(t,JointPlanner(b).plan(DETOUR_GOAL,seed=13))
        for a,c in zip(t.waypoints[:-1],t.waypoints[1:],strict=True):
            self.assertFalse(p._edge(np.array(a),np.array(c)))
        with self.assertRaisesRegex(MotionPlanningError,"No sampled collision-free route"):
            JointPlanner(b,detour_attempts=0).plan(DETOUR_GOAL)

    def test_actual_servo_tracking(self):
        b = backend()
        p = JointPlanner(b)
        q0 = p.checker.current_q
        goal = q0+[.25,.15,.05,.10,.05,-.10,.10]
        t = p.plan(goal)
        controller = MotionController(b)
        controller.start(t)
        start_grip = b.data.ctrl[controller.robot.gripper_actuator_id]
        while controller.state == "running":
            controller.step()
            q = controller.checker.current_q
            self.assertTrue(np.all(q >= LOW-1e-5) and np.all(q <= HIGH+1e-5))
        status = controller.status
        self.assertEqual(status.state,"completed",status.reason)
        self.assertLessEqual(status.rms_error_rad,.02)
        self.assertLessEqual(status.error,.01)
        self.assertEqual(b.tick,t.total_ticks)
        np.testing.assert_allclose(controller.checker.current_q,goal,atol=.01)
        self.assertEqual(b.data.ctrl[controller.robot.gripper_actuator_id],start_grip)

    def test_actual_detour_executes_without_collision(self):
        b = backend(True)
        p = JointPlanner(b)
        t = p.plan(DETOUR_GOAL)
        controller = MotionController(b)
        controller.start(t)
        while controller.state == "running":
            controller.step()
        self.assertEqual(controller.state, "completed",controller.reason)
        self.assertLessEqual(controller.status.rms_error_rad,.02)
        self.assertFalse(controller.checker.check_live())

    def test_executor_rejects_unsafe_trajectory(self):
        b = backend(True)
        p = JointPlanner(b)
        # Construct a value externally: valid timing is not proof of clearance.
        t = p._make([p.checker.current_q, OBSTACLE_GOAL],"external")
        with self.assertRaisesRegex(MotionPlanningError,"invalid in live scene"):
            MotionController(b).start(t)
        t = JointTrajectory(t.waypoints,(1,),t.dt_ns,t.collision_resolution_rad,0,"external")
        with self.assertRaisesRegex(ValueError,"speed or acceleration"):
            MotionController(b).start(t)
        self.assertEqual(b.tick,0)

    def test_control_cancel_and_unexpected_external_advance(self):
        b = backend()
        c = MotionController(b)
        p = JointPlanner(b)
        c.start(p.plan(p.checker.current_q+[.15,0,0,0,0,0,0]))
        for _ in range(40):
            c.step()
        tick=b.tick
        c.cancel()
        self.assertEqual(c.step().state,"cancelled")
        self.assertEqual(b.tick,tick)
        b.reset()
        c.start(p.plan(p.checker.current_q+[.15,0,0,0,0,0,0]))
        b.step()
        self.assertEqual(c.step().state,"failed")
        self.assertIn("outside controller",c.reason)

