"""Sample-checked static joint-space plans and live position-servo execution.

Planning uses MuJoCo contact generation on isolated scratch data copied from the
live scene. It is not continuous collision detection or a safety certification.
Payloads and other moving bodies are held fixed during planning; runtime checks
use the actual integrated state. Exact body-pair exemptions are explicit.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable
import numpy as np
import mujoco

from .panda import FER_LIMITS, PandaNativeModel

LOW = np.array([v.lower_rad for v in FER_LIMITS])
HIGH = np.array([v.upper_rad for v in FER_LIMITS])
VEL = np.array([v.velocity_rad_s for v in FER_LIMITS])
ACC = np.array([v.acceleration_rad_s2 for v in FER_LIMITS])


def _q(value: Iterable[float]) -> np.ndarray:
    value = np.asarray(tuple(value), dtype=float)
    if value.shape != (7,) or not np.isfinite(value).all():
        raise ValueError("Expected seven finite joint positions")
    if ((value < LOW) | (value > HIGH)).any():
        raise ValueError("Arm joint positions outside FER limits")
    return value


@dataclass(frozen=True, slots=True)
class CollisionHit:
    body_a: str
    body_b: str
    geom_a: str
    geom_b: str
    distance_m: float


class MotionPlanningError(ValueError):
    """A bounded planner failed or rejected an infeasible input."""


class JointCollisionChecker:
    def __init__(self, backend, *, prefix: str = "panda_", allowed_contacts=(),
                 penetration_tolerance_m: float = 1e-6):
        self.backend = backend
        self.model = backend.model
        self.robot = PandaNativeModel(self.model, prefix=prefix)
        self.arm_indices = list(self.robot.arm_qpos_indices)
        self.robot_bodies = frozenset((*self.robot.link_ids, self.robot.hand_body_id,
                                        *self.robot.finger_body_ids))
        self.allowed_contacts = frozenset(self._pair(v) for v in allowed_contacts)
        if not math.isfinite(penetration_tolerance_m) or penetration_tolerance_m < 0:
            raise ValueError("Invalid collision tolerance")
        self.penetration_tolerance_m = penetration_tolerance_m
        self.scratch = mujoco.MjData(self.model)
        self.samples = 0

    def _pair(self, value):
        value = tuple(value)
        if len(value) != 2 or not all(isinstance(v, str) and v for v in value):
            raise ValueError("Collision exemptions must be exact body-name pairs")
        if any(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, v) < 0 for v in value):
            raise ValueError("Unknown body in collision exemption")
        return frozenset(value)

    @property
    def current_q(self) -> np.ndarray:
        return self.backend.data.qpos[self.arm_indices].copy()

    def hits(self, data) -> tuple[CollisionHit, ...]:
        m = self.model
        output = []
        for contact in data.contact:
            geom_a, geom_b = int(contact.geom1), int(contact.geom2)
            if min(geom_a, geom_b) < 0:
                raise RuntimeError("Non-rigid contact is unsupported")
            body_a = int(m.geom_bodyid[geom_a])
            body_b = int(m.geom_bodyid[geom_b])
            if not ({body_a, body_b} & self.robot_bodies):
                continue
            if float(contact.dist) > -self.penetration_tolerance_m:
                continue
            names = (m.body(body_a).name, m.body(body_b).name)
            if frozenset(names) in self.allowed_contacts:
                continue
            output.append(CollisionHit(*names, m.geom(geom_a).name or str(geom_a),
                                        m.geom(geom_b).name or str(geom_b), float(contact.dist)))
        return tuple(output)

    def check_configuration(self, q: Iterable[float]) -> tuple[CollisionHit, ...]:
        q = _q(q)
        # Copy actual arm/finger/object poses and mocap; do not change live data.
        self.scratch.qpos[:] = self.backend.data.qpos
        self.scratch.qvel[:] = 0.
        self.scratch.mocap_pos[:] = self.backend.data.mocap_pos
        self.scratch.mocap_quat[:] = self.backend.data.mocap_quat
        self.scratch.qpos[self.arm_indices] = q
        mujoco.mj_forward(self.model, self.scratch)
        self.samples += 1
        return self.hits(self.scratch)

    def check_live(self) -> tuple[CollisionHit, ...]:
        return self.hits(self.backend.data)


@dataclass(frozen=True, slots=True)
class JointTrajectory:
    waypoints: tuple[tuple[float, ...], ...]
    segment_ticks: tuple[int, ...]
    dt_ns: int
    collision_resolution_rad: float
    collision_samples: int
    strategy: str

    @property
    def total_ticks(self) -> int:
        return sum(self.segment_ticks)

    @property
    def duration_s(self) -> float:
        return self.total_ticks * self.dt_ns / 1e9

    @property
    def start(self) -> tuple[float, ...]:
        return self.waypoints[0]

    @property
    def goal(self) -> tuple[float, ...]:
        return self.waypoints[-1]

    def sample(self, tick: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Joint position, velocity and acceleration, rest-to-rest per segment."""
        if type(tick) is not int or tick < 0:
            raise ValueError("tick must be a nonnegative integer")
        return self.sample_progress(tick)

    def sample_progress(self, progress: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample a fractional nominal tick; the authoritative clock remains discrete.

        Derivatives are with respect to nominal trajectory time. The trusted
        controller applies its commanded time scale before sending references.
        """
        if type(progress) not in (int, float) or not math.isfinite(progress) or progress < 0:
            raise ValueError("progress must be a nonnegative finite number")
        remaining = min(progress, self.total_ticks)
        for index, duration in enumerate(self.segment_ticks):
            if remaining <= duration:
                u = remaining / duration
                seconds = duration * self.dt_ns / 1e9
                base = np.asarray(self.waypoints[index], dtype=float)
                delta = np.asarray(self.waypoints[index + 1], dtype=float) - base
                blend = u**3 * (10 + u * (-15 + 6*u))
                slope = 30*u*u*(1-u)**2
                curvature = 60*u*(1-u)*(1-2*u)
                return base + delta*blend, delta*slope/seconds, delta*curvature/seconds**2
            remaining -= duration
        raise AssertionError("Malformed trajectory")


class JointPlanner:
    """Direct or bounded seeded detour search with explicit contact sampling."""
    def __init__(self, backend, *, prefix: str = "panda_", allowed_contacts=(),
                 resolution_rad: float = .02, speed_scale: float = .20,
                 acceleration_scale: float = .20, detour_attempts: int = 96,
                 max_samples: int = 16000, penetration_tolerance_m: float = 1e-6, goal_margin_rad: float = .005):
        if not 0 < resolution_rad <= .1 or not 0 < speed_scale <= 1 or not 0 < acceleration_scale <= 1:
            raise ValueError("Invalid motion resolution or speed ratio")
        if type(detour_attempts) is not int or detour_attempts < 0 or type(max_samples) is not int or max_samples < 2:
            raise ValueError("Invalid planner search budget")
        self.backend = backend
        self.checker = JointCollisionChecker(backend, prefix=prefix,
                                             allowed_contacts=allowed_contacts,
                                             penetration_tolerance_m=penetration_tolerance_m)
        self.resolution = resolution_rad
        self.speed_scale = speed_scale
        self.acceleration_scale = acceleration_scale
        self.detour_attempts = detour_attempts
        self.max_samples = max_samples
        if not math.isfinite(goal_margin_rad) or not 0 <= goal_margin_rad < .1:
            raise ValueError("Invalid goal joint-limit margin")
        self.goal_margin_rad = goal_margin_rad

    def check_configuration(self, q: Iterable[float]) -> tuple[CollisionHit, ...]:
        return self.checker.check_configuration(q)

    def _edge(self, a: np.ndarray, b: np.ndarray) -> tuple[CollisionHit, ...]:
        count = max(1, int(math.ceil(np.max(np.abs(b-a)) / self.resolution)))
        for i in range(count + 1):
            if self.checker.samples >= self.max_samples:
                raise MotionPlanningError("Collision sample budget exhausted")
            hits = self.check_configuration(a + (b-a)*(i/count))
            if hits:
                return hits
        return ()

    def _make(self, waypoints, strategy) -> JointTrajectory:
        dt = self.backend.dt_ns / 1e9
        ticks = []
        for a, b in zip(waypoints[:-1], waypoints[1:], strict=True):
            delta = np.abs(b-a)
            # Quintic maximum s'=1.875; maximum |s''|=10/sqrt(3).
            duration = max(float(np.max(1.875*delta / (VEL*self.speed_scale))),
                           float(np.max(np.sqrt((10/math.sqrt(3))*delta / (ACC*self.acceleration_scale)))),
                           .1)
            ticks.append(max(1, int(math.ceil(duration / dt))))
        return JointTrajectory(tuple(tuple(float(x) for x in v) for v in waypoints),
                               tuple(ticks), self.backend.dt_ns, self.resolution,
                               self.checker.samples, strategy)

    def plan(self, goal, start=None, *, seed: int = 0) -> JointTrajectory:
        self.checker.samples = 0
        try:
            start = _q(self.checker.current_q if start is None else start)
            goal = _q(goal)
        except ValueError as exc:
            raise MotionPlanningError(str(exc)) from exc
        if ((goal < LOW+self.goal_margin_rad) | (goal > HIGH-self.goal_margin_rad)).any():
            raise MotionPlanningError("target lacks joint-limit servo headroom")
        for label, q in (("start", start), ("target", goal)):
            hits = self.check_configuration(q)
            if hits:
                raise MotionPlanningError(f"{label} collides: {hits[0].body_a}/{hits[0].body_b}")
        direct = self._edge(start, goal)
        if not direct:
            return self._make([start, goal], "direct")
        # Try deterministic local axis detours before seeded broad samples.
        # Single-stop detours avoid optimizing an unproven continuous curve.
        midpoint = (start+goal)/2
        candidates = []
        for delta in (.25, .5, 1.0, 1.5):
            for index in range(7):
                for sign in (-1, 1):
                    q = midpoint.copy()
                    q[index] += sign*delta
                    candidates.append(np.clip(q, LOW+max(.01,self.goal_margin_rad), HIGH-max(.01,self.goal_margin_rad)))
        rng = np.random.default_rng(seed)
        for _ in range(max(0, self.detour_attempts-len(candidates))):
            candidates.append(rng.uniform(LOW+max(.05,self.goal_margin_rad), HIGH-max(.05,self.goal_margin_rad)))
        for q in candidates[:self.detour_attempts]:
            if self.check_configuration(q):
                continue
            if not self._edge(start, q) and not self._edge(q, goal):
                return self._make([start, q, goal], "detour")
        pair = f"{direct[0].body_a}/{direct[0].body_b}"
        raise MotionPlanningError(f"No sampled collision-free route in bounded search; direct hits {pair}")


@dataclass(frozen=True, slots=True)
class MotionStatus:
    state: str
    tick: int
    error: float
    reason: str
    rms_error_rad: float
    max_speed_rad_s: float


@dataclass(frozen=True, slots=True)
class MotionSample:
    tick: int
    elapsed: int
    target_q: tuple[float, ...]
    target_velocity: tuple[float, ...]
    actual_q: tuple[float, ...]
    actual_velocity: tuple[float, ...]
    trajectory_tick: float = 0.0
    speed_factor: float = 1.0


class MotionController:
    """One authoritative physics step per call; no position teleportation."""
    def __init__(self, backend, *, prefix: str = "panda_", allowed_contacts=(),
                 tracking_tolerance_rad: float = .10, endpoint_tolerance_rad: float = .008,
                 settle_timeout_s: float = 2., penetration_tolerance_m: float = 1e-6, record_trace: bool = False, goal_margin_rad: float = .005):
        self.backend = backend
        self.checker = JointCollisionChecker(backend, prefix=prefix, allowed_contacts=allowed_contacts,
                                             penetration_tolerance_m=penetration_tolerance_m)
        self.robot = self.checker.robot
        self.q_indices = list(self.robot.arm_qpos_indices)
        self.d_indices = list(self.robot.arm_dof_indices)
        self.a_indices = list(self.robot.arm_actuator_ids)
        self.gain = backend.model.actuator_gainprm[self.a_indices, 0].copy()
        self.damping = -backend.model.actuator_biasprm[self.a_indices, 2].copy()
        if not 0 < endpoint_tolerance_rad <= tracking_tolerance_rad or settle_timeout_s <= 0:
            raise ValueError("Invalid tracking tolerances")
        self.tracking_tolerance = tracking_tolerance_rad
        self.endpoint_tolerance = endpoint_tolerance_rad
        self.settle_ticks = int(math.ceil(settle_timeout_s / (backend.dt_ns / 1e9)))
        self.trajectory = None
        self.elapsed = 0
        self.trajectory_tick = 0.
        self._settle_elapsed = 0
        self._speed_factor = 1.
        self._previous_speed_factor = 1.
        self.state = "idle"
        self.reason = ""
        self.error = 0.
        self._sum_squared = 0.
        self._count = 0
        self._max_speed = 0.
        self._hold = None
        self.expected_tick = backend.tick
        self.record_trace = bool(record_trace)
        if not math.isfinite(goal_margin_rad) or not 0 <= goal_margin_rad < .1:
            raise ValueError("Invalid goal joint-limit margin")
        self.goal_margin_rad = goal_margin_rad
        self._trace: list[MotionSample] = []
        self._prepared = None

    @property
    def speed_factor(self) -> float:
        return self._speed_factor

    def set_speed_factor(self, factor: float) -> None:
        """Use slower arm trajectory references without skipping physics ticks.

        A zero (protective stop) is deliberately not a time scale; the caller
        must cancel/hold. Inertia means actual velocity cannot instantaneously
        equal a new reference limit. This is simulated reference limiting,
        not safety-rated braking or an override of actual joint-limit checks.
        """
        if type(factor) not in (int, float) or not math.isfinite(factor) or not 0 < factor <= 1:
            raise ValueError("Speed factor must be finite and in (0, 1]; cancel for stop")
        if self._prepared is not None:
            raise RuntimeError("Cannot change speed factor during a prepared tick")
        self._speed_factor = float(factor)

    @property
    def trace(self) -> tuple[MotionSample, ...]:
        return tuple(self._trace)

    @property
    def status(self) -> MotionStatus:
        return MotionStatus(self.state, self.backend.tick, self.error, self.reason,
                            math.sqrt(self._sum_squared/max(1, self._count)), self._max_speed)

    def start(self, trajectory: JointTrajectory) -> MotionStatus:
        if self.state == "running":
            raise RuntimeError("A trajectory is already running")
        if not isinstance(trajectory, JointTrajectory) or trajectory.dt_ns != self.backend.dt_ns:
            raise ValueError("Trajectory uses incompatible timestep")
        if (len(trajectory.waypoints) < 2 or len(trajectory.segment_ticks) != len(trajectory.waypoints)-1
                or any(type(t) is not int or t < 1 for t in trajectory.segment_ticks)):
            raise ValueError("Malformed trajectory")
        qs = [_q(q) for q in trajectory.waypoints]
        if any(((q < LOW+self.goal_margin_rad) | (q > HIGH-self.goal_margin_rad)).any() for q in qs[1:]):
            raise MotionPlanningError("trajectory waypoint lacks joint-limit servo headroom")
        if np.max(np.abs(self.checker.current_q-qs[0])) > self.endpoint_tolerance:
            raise ValueError("Trajectory start does not match actual arm pose")
        # Recheck the static route at execution time. A trajectory's provenance
        # is not a permission to execute against a changed scene.
        planner = JointPlanner(self.backend, prefix=self.robot.prefix,
                                allowed_contacts=self.checker.allowed_contacts,
                                resolution_rad=min(.02, trajectory.collision_resolution_rad),
                                penetration_tolerance_m=self.checker.penetration_tolerance_m)
        for a,b,t in zip(qs[:-1], qs[1:], trajectory.segment_ticks, strict=True):
            duration = t*self.backend.dt_ns / 1e9
            delta = np.abs(b-a)
            if (np.any(1.875*delta/duration > VEL+1e-10)
                    or np.any(10/math.sqrt(3)*delta/duration**2 > ACC+1e-10)):
                raise ValueError("Trajectory exceeds joint speed or acceleration bounds")
            if planner._edge(a,b):
                raise MotionPlanningError("Trajectory invalid in live scene")
        self.trajectory = trajectory
        self.elapsed = 0
        self.trajectory_tick = 0.
        self._settle_elapsed = 0
        self._previous_speed_factor = self._speed_factor
        self.state = "running"
        self.reason = ""
        self.error = 0.
        self._sum_squared = 0.
        self._count = 0
        self._max_speed = 0.
        self.expected_tick = self.backend.tick
        self._trace.clear()
        self._prepared = None
        return self.status

    def _command(self, target, velocity, acceleration):
        data = self.backend.data
        # Cancel gravity/bias and viscous actuator steady error. Feedforward
        # acceleration uses the actual mass matrix, while the native PD law
        # supplies feedback. Keep declared actuator force and control limits.
        acceleration_full = np.zeros(self.backend.model.nv)
        acceleration_full[self.d_indices] = acceleration
        mass_acc = np.zeros_like(acceleration_full)
        mujoco.mj_mulM(self.backend.model, data, mass_acc, acceleration_full)
        torque_ff = (data.qfrc_bias[self.d_indices] - data.qfrc_passive[self.d_indices]
                     + mass_acc[self.d_indices])
        ctrl = data.ctrl.copy()
        ctrl[self.a_indices] = np.clip(target + (self.damping*velocity+torque_ff)/self.gain,
                                      LOW, HIGH)
        self.backend.set_controls(ctrl)

    def _finish(self, state, reason):
        self.state = state
        self.reason = reason
        self._prepared = None
        self._hold = np.clip(self.checker.current_q, LOW, HIGH)
        self._command(self._hold, np.zeros(7), np.zeros(7))
        return self.status

    def cancel(self) -> MotionStatus:
        if self.state == "running":
            return self._finish("cancelled", "Cancelled by caller; position hold commanded")
        return self.status

    def prepare_tick(self) -> bool:
        """Prepare actuator command without advancing the authoritative kernel.

        True means the caller must execute precisely one backend tick then
        call finish_tick. This supports other actor commands on the same
        simulation clock. False means no physical tick is requested.
        """
        if self._prepared is not None:
            raise RuntimeError("Motion tick already prepared")
        if self.state != "running":
            return False
        if self.backend.tick != self.expected_tick:
            self._finish("failed", "Physics advanced outside controller")
            return False
        hits = self.checker.check_live()
        if hits:
            self._finish("failed", f"Unexpected contact {hits[0].body_a}/{hits[0].body_b}")
            return False
        self.elapsed += 1  # physical controller ticks, not trajectory phase
        if self.trajectory_tick >= self.trajectory.total_ticks:
            self._settle_elapsed += 1
        self.trajectory_tick = min(self.trajectory.total_ticks, self.trajectory_tick+self._speed_factor)
        target, nominal_velocity, nominal_acceleration = self.trajectory.sample_progress(self.trajectory_tick)
        velocity = nominal_velocity * self._speed_factor
        # Chain rule for time dilation. Bound feed-forward during a scale
        # transition; actual actuator and joint limits remain independent.
        factor_rate = (self._speed_factor-self._previous_speed_factor)/(self.backend.dt_ns/1e9)
        acceleration = np.clip(nominal_acceleration*self._speed_factor**2 + nominal_velocity*factor_rate,
                               -ACC, ACC)
        self._previous_speed_factor = self._speed_factor
        self._command(target, velocity, acceleration)
        self._prepared = (self.backend.tick, target, velocity)
        return True

    def finish_tick(self) -> MotionStatus:
        """Observe the actual state after exactly one shared physical tick."""
        if self._prepared is None:
            raise RuntimeError("No motion tick prepared")
        tick, target, velocity = self._prepared
        self._prepared = None
        if self.backend.tick != tick + 1:
            return self._finish("failed", "Expected exactly one shared physics tick")
        self.expected_tick = self.backend.tick
        q = self.checker.current_q
        qdot = self.backend.data.qvel[self.d_indices]
        if self.record_trace:
            self._trace.append(MotionSample(self.backend.tick, self.elapsed,
                tuple(map(float,target)), tuple(map(float,velocity)),
                tuple(map(float,q)), tuple(map(float,qdot)), self.trajectory_tick, self._speed_factor))
        error = q-target
        self.error = float(np.max(np.abs(error)))
        self._sum_squared += float(error @ error)
        self._count += len(error)
        self._max_speed = max(self._max_speed, float(np.max(np.abs(qdot))))
        if ((q < LOW-1e-5) | (q > HIGH+1e-5)).any():
            return self._finish("failed", "Actual joint limit exceeded")
        if (np.abs(qdot) > VEL+1e-3).any():
            return self._finish("failed", "Actual joint speed limit exceeded")
        hits = self.checker.check_live()
        if hits:
            return self._finish("failed", f"Unexpected contact {hits[0].body_a}/{hits[0].body_b}")
        if self.error > self.tracking_tolerance:
            return self._finish("failed", "Tracking tolerance exceeded")
        if self.trajectory_tick >= self.trajectory.total_ticks:
            if self.error <= self.endpoint_tolerance and np.max(np.abs(qdot)) <= .03:
                return self._finish("completed", "Endpoint and speed tolerance met")
            if self._settle_elapsed >= self.settle_ticks:
                return self._finish("failed", "Endpoint settling timed out")
        return self.status

    def step(self) -> MotionStatus:
        """Compatibility single-controller execution of one physical tick."""
        if self.prepare_tick():
            self.backend.step()
            return self.finish_tick()
        return self.status
