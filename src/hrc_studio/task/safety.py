"""Shared-workcell sampled geometric protective supervision.

This trusted component reads collision geometry, not latent human or policy
state. It never commands actuators, advances the clock, or claims certified
human safety. A stopped result is a hard constraint for the scheduler.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import mujoco as mj
import numpy as np

from ..core.contracts import ActionCandidate, PhysicsSnapshot


@dataclass(frozen=True, slots=True)
class SafetyConfig:
    stop_distance_m: float = .10
    resume_distance_m: float = .12
    measurement_limit_m: float = .25
    clear_ticks_required: int = 25
    slow_distance_m: float = .20
    slow_factor: float = .5

    def __post_init__(self):
        numbers = (self.stop_distance_m, self.resume_distance_m, self.measurement_limit_m, self.slow_distance_m, self.slow_factor)
        if any(type(x) not in (float, int) or not math.isfinite(x) for x in numbers):
            raise ValueError("distance settings must be finite numbers")
        if not (0 < self.stop_distance_m < self.resume_distance_m <= self.slow_distance_m <= self.measurement_limit_m):
            raise ValueError("require 0 < stop < resume <= slow <= measurement limit")
        if not 0 < self.slow_factor < 1:
            raise ValueError("slow_factor must be in (0, 1)")
        if type(self.clear_ticks_required) is not int or self.clear_ticks_required < 1:
            raise ValueError("clear_ticks_required must be a positive integer")


@dataclass(frozen=True, slots=True)
class ClosestPair:
    geom_a: str
    geom_b: str
    body_a: str
    body_b: str
    distance_m: float


@dataclass(frozen=True, slots=True)
class SafetyReading:
    tick: int
    human_robot_distance_m: float | None
    obstacle_distance_m: float | None
    human_robot_pair: ClosestPair | None
    obstacle_pair: ClosestPair | None
    stopped: bool
    reason: str
    clear_ticks: int
    speed_limit_factor: float

    @property
    def permit_motion(self) -> bool:
        return not self.stopped


@dataclass(frozen=True, slots=True)
class SafetyEvent:
    tick: int
    kind: str
    reason: str
    human_robot_distance_m: float | None
    obstacle_distance_m: float | None
    speed_limit_factor: float


class SafetySupervisor:
    """Sample collision-geometry distance and latch stops with hysteresis.

    Distances beyond measurement_limit_m are reported as that lower bound
    with no closest pair. The reduced speed factor is advisory until applied
    by trusted motion control. A missing monitored category is represented by
    None (for example a scene without a human or obstacle). Geometries tagged
    with the obstacle body or geom prefixes are considered intrusions.
    A release requires consecutive clear sampled ticks. Multiple observations
    at one tick cannot accelerate release; skipped ticks cannot prove it.
    """

    def __init__(self, backend, config: SafetyConfig = SafetyConfig(), *,
                 robot_prefix: str = "panda_", human_prefix: str = "human_",
                 obstacle_prefixes=("test_obstacle", "obstacle", "intrusion")):
        if not isinstance(config, SafetyConfig):
            raise TypeError("SafetyConfig required")
        if not isinstance(robot_prefix, str) or not isinstance(human_prefix, str) or not robot_prefix or not human_prefix:
            raise ValueError("prefixes must be nonempty strings")
        obstacle_prefixes = tuple(obstacle_prefixes)
        if any(not isinstance(x, str) or not x for x in obstacle_prefixes):
            raise ValueError("obstacle prefixes must be nonempty strings")
        self.backend = backend
        self.config = config
        model = backend.model
        robot, human, obstacles = [], [], []
        self._geom_names = tuple(
            model.geom(i).name or f"{model.body(int(model.geom_bodyid[i])).name}:geom{i}"
            for i in range(model.ngeom))
        self._body_names = tuple(model.body(int(model.geom_bodyid[i])).name or "world"
                                 for i in range(model.ngeom))
        for i, (g, b) in enumerate(zip(self._geom_names, self._body_names, strict=True)):
            # Render meshes without physical collision flags are excluded.
            if not (model.geom_contype[i] or model.geom_conaffinity[i]):
                continue
            if b.startswith(robot_prefix):
                robot.append(i)
            elif b.startswith(human_prefix):
                human.append(i)
            elif b.startswith(obstacle_prefixes) or g.startswith(obstacle_prefixes):
                obstacles.append(i)
        self._human_pairs = tuple((a, b) for a in robot for b in human)
        self._obstacle_pairs = tuple((a, b) for a in (*robot, *human) for b in obstacles)
        self._pairs = frozenset(tuple(sorted(pair)) for pair in (*self._human_pairs, *self._obstacle_pairs))
        self._human_keys = frozenset(tuple(sorted(pair)) for pair in self._human_pairs)
        self._obstacle_keys = frozenset(tuple(sorted(pair)) for pair in self._obstacle_pairs)
        self._robot_ids = tuple(robot)
        self._human_ids = tuple(human)
        self._obstacle_ids = tuple(obstacles)
        self._human_pair_array = np.asarray(self._human_pairs, dtype=int).reshape(-1, 2)
        self._obstacle_pair_array = np.asarray(self._obstacle_pairs, dtype=int).reshape(-1, 2)
        self._reset_state()

    def _reset_state(self):
        self._stopped = False
        self._reason = "clear"
        self._speed_limit_factor = 1.0
        self._external_stop: str | None = None
        self._clear = 0
        self._last_tick: int | None = None
        self._last_clear_tick: int | None = None
        self._reading: SafetyReading | None = None
        self._events: list[SafetyEvent] = []

    def reset(self):
        """Reset monitor history when the originating backend is reset."""
        self._reset_state()

    @property
    def permit_motion(self):
        return not self._stopped and self._external_stop is None

    @property
    def last_reading(self) -> SafetyReading | None:
        """Most recent sampled reading, or None before observation/reset."""
        return self._reading

    @property
    def events(self):
        return tuple(self._events)

    @property
    def monitored_geometry_counts(self):
        return (len(self._robot_ids), len(self._human_ids), len(self._obstacle_ids))

    def _pair(self, i, j, value):
        return ClosestPair(self._geom_names[i], self._geom_names[j],
                           self._body_names[i], self._body_names[j], value)

    def _nearest(self, pairs, contacts, keys):
        if len(pairs) == 0:
            return None, None
        model, data = self.backend.model, self.backend.data
        cap = self.config.measurement_limit_m
        best = cap
        nearest = None
        # A contact's engine-supplied distance backs up the narrow phase,
        # including penetrating geometries present in the endpoint contacts.
        for key, (i, j, distance) in contacts.items():
            if key in keys and distance < best:
                best, nearest = distance, self._pair(i, j, distance)
        # Bounding-sphere rejection only for strictly positive radii.
        # The remaining pairs use MuJoCo's native signed distance.
        a, b = pairs[:, 0], pairs[:, 1]
        r1, r2 = model.geom_rbound[a], model.geom_rbound[b]
        if not np.isfinite(data.geom_xpos[a]).all() or not np.isfinite(data.geom_xpos[b]).all():
            raise RuntimeError("nonfinite monitored geometry transform")
        radius = r1 + r2
        lower = np.linalg.norm(data.geom_xpos[a] - data.geom_xpos[b], axis=1) - radius
        # Some geom types such as planes have zero radii; never reject those.
        candidates = np.flatnonzero((r1 <= 0) | (r2 <= 0) | (lower <= best))
        for k in candidates:
            i, j = int(a[k]), int(b[k])
            # Positive distmax finds penetration as well as distances. Once
            # a penetration is known, retain querying candidates at zero range.
            distance = float(mj.mj_geomDistance(model, data, i, j, max(best, 1e-9), None))
            if not math.isfinite(distance):
                raise RuntimeError("nonfinite monitored geometry distance")
            if distance < best:
                best, nearest = distance, self._pair(i, j, distance)
        return float(best), nearest

    def _measure(self, refresh):
        model, data = self.backend.model, self.backend.data
        if refresh:
            # Trusted command-preflight: update transforms from qpos/mocap
            # without integrating. Existing contacts then describe the prior
            # endpoint, so rely only on the refreshed geometry distances.
            mj.mj_kinematics(model, data)
        contacts = {}
        if not refresh:
            for idx in range(data.ncon):
                c = data.contact[idx]
                i, j = int(c.geom1), int(c.geom2)
                key = tuple(sorted((i, j)))
                if key in self._pairs:
                    distance = float(c.dist)
                    if not math.isfinite(distance):
                        raise RuntimeError("nonfinite monitored contact distance")
                    if key not in contacts or distance < contacts[key][2]:
                        contacts[key] = i, j, distance
        dh, ph = self._nearest(self._human_pair_array, contacts, self._human_keys)
        do, po = self._nearest(self._obstacle_pair_array, contacts, self._obstacle_keys)
        return dh, do, ph, po

    def request_stop(self, reason: str):
        """Latch an externally observed stop or interruption."""
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("stop reason required")
        self._external_stop = reason
        return self.observe()

    def clear_external_stop(self):
        """Remove the external request; geometry and dwell still gate release."""
        self._external_stop = None
        return self.observe()

    def observe(self, *, refresh_kinematics=False) -> SafetyReading:
        tick = self.backend.tick
        if self._last_tick is not None and tick < self._last_tick:
            raise ValueError("safety time moved backwards; reset supervisor with backend")
        try:
            dh, do, ph, po = self._measure(refresh_kinematics)
            geometry_error = None
        except (RuntimeError, ValueError, ArithmeticError, TypeError) as exc:
            dh = do = ph = po = None
            geometry_error = f"geometry_unavailable: {exc}"
        hazards = []
        if geometry_error:
            hazards.append(geometry_error)
        if self._external_stop is not None:
            hazards.append("external: " + self._external_stop)
        if dh is not None and dh <= self.config.stop_distance_m:
            hazards.append("human_robot_penetration" if dh < 0 else "human_robot_proximity")
        if do is not None and do <= self.config.stop_distance_m:
            hazards.append("obstacle_penetration" if do < 0 else "obstacle_proximity")
        distances = [value for value in (dh, do) if value is not None]
        all_clear = (geometry_error is None and self._external_stop is None
                     and all(value >= self.config.resume_distance_m for value in distances))
        prior_factor = self._speed_limit_factor
        prior_stopped = self._stopped
        prior_reason = self._reason
        if hazards:
            self._stopped = True
            self._reason = "; ".join(hazards)
            self._clear = 0
            self._last_clear_tick = None
        elif self._stopped:
            if all_clear:
                if self._last_clear_tick != tick:
                    self._clear = self._clear + 1 if self._last_clear_tick == tick - 1 else 1
                    self._last_clear_tick = tick
                if self._clear >= self.config.clear_ticks_required:
                    self._stopped = False
                    self._reason = "clear"
            else:
                self._clear = 0
                self._last_clear_tick = None
                self._reason = "clearance_below_resume_threshold"
        else:
            self._reason = "clear"
        self._speed_limit_factor = (0.0 if self._stopped else self.config.slow_factor
                                    if any(d < self.config.slow_distance_m for d in distances) else 1.0)
        if not self._stopped:
            self._reason = "slow_proximity" if self._speed_limit_factor < 1 else "clear"
        self._last_tick = tick
        self._reading = SafetyReading(tick, dh, do, ph, po,
                                      self._stopped, self._reason, self._clear, self._speed_limit_factor)
        if prior_stopped != self._stopped:
            self._events.append(SafetyEvent(tick, "protective_stop" if self._stopped else "resume",
                                            self._reason, dh, do, self._speed_limit_factor))
        elif self._stopped and self._reason != prior_reason:
            self._events.append(SafetyEvent(tick, "stop_reason_changed", self._reason,
                                            dh, do, self._speed_limit_factor))
        elif not self._stopped and prior_factor != self._speed_limit_factor:
            self._events.append(SafetyEvent(tick, "speed_reduced" if self._speed_limit_factor < 1 else "speed_restored",
                                            self._reason, dh, do, self._speed_limit_factor))
        return self._reading

    def evaluate(self, snapshot: PhysicsSnapshot, candidates: tuple[ActionCandidate, ...]):
        """Apply dispatch mask without changing other rejected alternatives."""
        if not isinstance(snapshot, PhysicsSnapshot) or snapshot.tick != self.backend.tick:
            raise ValueError("current trusted snapshot required")
        reading = self.observe()
        if reading.permit_motion:
            return tuple(candidates)
        return tuple(replace(c, feasible=False, rejection_reason="protective_stop: " + reading.reason)
                     if c.feasible and c.kind in {"dispatch", "assign"} else c
                     for c in candidates)



