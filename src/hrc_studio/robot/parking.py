"""Sample-checked native parking motion for the assembly_human_v1 workcell.

The trusted scheduler must reserve the robot and prevent human commands while
parking. This controller never advances physics itself and never modifies live
joint coordinates. The minimum planning separation exceeds the independent
safety stop threshold. The known pose is not a universally safe configuration:
it has been evaluated against the specific surrogate workcell and task routes.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np

from .motion import CollisionHit, JointCollisionChecker, JointPlanner, MotionController
from .panda import PandaNativeModel
from ..task.safety import SafetyConfig, SafetySupervisor

# The workcell's Panda home keyframe: stationary robot points away from
# assembly fixtures and human workspace. Never assign this to live qpos.
PARK_Q = (0., 0., 0., -1.57079, 0., 1.57079, -.7853)
PARK_ERROR_RAD = .005
PARK_VEL_RAD_S = .03
PLAN_CLEARANCE_M = .12


def _clearance(reading):
    # A missing human category is not proof of a parked collaborative robot.
    if reading.human_robot_distance_m is None:
        return None
    values = [reading.human_robot_distance_m]
    if reading.obstacle_distance_m is not None:
        values.append(reading.obstacle_distance_m)
    return min(values)


def is_robot_parked(backend) -> bool:
    """Measured endpoint, rest, open fingers command, no contacts, separation.

    Custody remains the responsibility of the trusted scheduler; call only
    after its part-release check, never treat this as an object-release test.
    """
    robot = PandaNativeModel(backend.model, prefix="panda_")
    q = backend.data.qpos[list(robot.arm_qpos_indices)]
    qdot = backend.data.qvel[list(robot.arm_dof_indices)]
    if (not np.isfinite(q).all() or not np.isfinite(qdot).all()
            or np.max(np.abs(q-PARK_Q)) > PARK_ERROR_RAD
            or np.max(np.abs(qdot)) > PARK_VEL_RAD_S
            or backend.data.ctrl[robot.gripper_actuator_id] < 254.9
            or min(backend.data.qpos[list(robot.finger_qpos_indices)]) < .037):
        return False
    checker = JointCollisionChecker(backend, penetration_tolerance_m=1e-5)
    if checker.check_live():
        return False
    distance = _clearance(SafetySupervisor(backend).observe())
    return distance is not None and distance >= PLAN_CLEARANCE_M


class _ClearancePlanner(JointPlanner):
    """Add human/obstacle signed-distance checks to every contact-plan sample."""
    def __init__(self, backend):
        super().__init__(backend, resolution_rad=.015, speed_scale=.24,
                         acceleration_scale=.25, detour_attempts=96,
                         max_samples=12000, penetration_tolerance_m=1e-5)
        # Reuse native geometry distance evaluator on isolated planner scratch.
        scratch_backend = SimpleNamespace(model=backend.model, data=self.checker.scratch, tick=backend.tick)
        self.monitor = SafetySupervisor(scratch_backend)

    def check_configuration(self, q):
        hits = super().check_configuration(q)
        if hits:
            return hits
        reading = self.monitor.observe()
        distance = _clearance(reading)
        if distance is None or distance < PLAN_CLEARANCE_M:
            pair = reading.human_robot_pair if reading.human_robot_distance_m == distance else reading.obstacle_pair
            return (CollisionHit(pair.body_a if pair else "robot", pair.body_b if pair else "unknown_clearance",
                                 pair.geom_a if pair else "", pair.geom_b if pair else "",
                                 distance if distance is not None else -1.),)
        return ()


@dataclass(frozen=True, slots=True)
class ParkingStatus:
    state: str
    stage: str
    tick: int
    reason: str
    clearance_m: float | None
    endpoint_error_rad: float
    strategy: str

    @property
    def terminal(self):
        return self.state in {"completed", "failed", "cancelled"}


class RobotParkingController:
    """Shared-clock controller for a released and open-gripper Panda."""
    held_parts = ()

    def __init__(self, backend, *, seed: int = 0):
        self.backend = backend
        self.seed = seed
        self.monitor = SafetySupervisor(backend, SafetyConfig())
        self.motion = MotionController(backend, endpoint_tolerance_rad=.003,
                                       tracking_tolerance_rad=.1, settle_timeout_s=2.,
                                       penetration_tolerance_m=1e-5)
        self._state = "running"
        self._reason = ""
        self._clearance = None
        self._strategy = ""
        self._speed_factor = 1.
        self.expected_tick = backend.tick
        if (backend.data.ctrl[self.motion.robot.gripper_actuator_id] < 254.9
                or min(backend.data.qpos[list(self.motion.robot.finger_qpos_indices)]) < .037):
            self._stop("failed", "Parking refused: open gripper required")

    @property
    def status(self):
        error = float(np.max(np.abs(self.motion.checker.current_q - PARK_Q)))
        return ParkingStatus(self._state,"park",self.backend.tick,self._reason,
                             self._clearance,error,self._strategy)

    def set_speed_factor(self, factor):
        if not np.isfinite(factor) or not 0 < factor <= 1:
            raise ValueError("Parking speed factor must be in (0,1]")
        self._speed_factor = float(factor)
        self.motion.set_speed_factor(factor)

    def _stop(self, state, reason):
        self.motion.cancel()
        self._state, self._reason = state, str(reason)
        return self.status

    def cancel(self):
        if self._state == "running":
            return self._stop("cancelled", "Parking cancelled; hold commanded")
        return self.status

    def _live_clear(self):
        reading = self.monitor.observe()
        self._clearance = _clearance(reading)
        return self._clearance is not None and reading.permit_motion

    def prepare_tick(self):
        if self.status.terminal:
            return False
        if self.backend.tick != self.expected_tick:
            self._stop("failed", "Physics advanced outside parking controller")
            return False
        if not self._live_clear():
            self._stop("failed", "Parking refused: proximity hazard or unavailable clearance")
            return False
        try:
            if self.motion.state == "idle":
                if is_robot_parked(self.backend):
                    self._strategy = "already_parked"
                    self._stop("completed", "Measured parking endpoint already verified")
                    return False
                plan = _ClearancePlanner(self.backend).plan(PARK_Q, seed=self.seed)
                self._strategy = plan.strategy
                self.motion.start(plan)
                self.motion.set_speed_factor(self._speed_factor)
            result = self.motion.prepare_tick()
            if not result:
                self._stop("failed", self.motion.status.reason or "Parking command refused")
            return result
        except (ValueError, RuntimeError) as exc:
            self._stop("failed", str(exc))
            return False

    def finish_tick(self):
        if self.status.terminal:
            return self.status
        result = self.motion.finish_tick()
        self.expected_tick = self.backend.tick
        if not self._live_clear():
            return self._stop("failed", "Protective separation violated during parking")
        if result.state == "completed":
            if is_robot_parked(self.backend):
                return self._stop("completed", "Parking endpoint, rest, contact and separation verified")
            return self._stop("failed", "Parking endpoint not verified")
        if result.state != "running":
            return self._stop("failed", result.reason)
        return self.status

