"""Trusted worker model to native motion bridge.

The sampled duration is used only for a bounded motion-reference cap, not as
an execution deadline or success signal.  The worker's random draw and latent
state must never enter a policy-facing Observation.  Controller and coordinator
still own physical execution and independent verification, respectively.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

from ..core.contracts import LatentHumanState
from ..core.rng import KeyedRNG
from .behaviour import HumanAttempt, HumanBehaviour


def _positive(value: float, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _tick(value: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("tick must be a nonnegative integer")
    return value


@dataclass(slots=True)
class _Attempt:
    sampled: HumanAttempt
    nominal_duration_s: float
    reference_factor: float
    started_tick: int
    start_state: LatentHumanState
    working_ticks: int = 0


class PhysicalWorkerRuntime:
    """One trusted human model instance, keyed RNG, and authoritative tick cursor.

    ``begin_attempt`` is called at dispatch; ``advance_tick`` is called once
    after *each* native step (including idle, startup and protective stops).
    ``end_attempt`` takes only the independently verified scheduler outcome.
    It does not emit reports. Submit actual elapsed time and success separately
    through OutcomeSensor, which handles delay, noise and missing observations.

    Reference cap = clip(nominal_duration / sampled_duration, min_factor, 1).
    Fast samples cannot command faster than the existing validated human speed.
    Native dwell time, safety stops, path length and controller faults can all
    make realised duration different from the sampled model duration.
    """

    def __init__(self, model: HumanBehaviour, *, seed: int, dt_ns: int,
                 initial_tick: int = 0, min_speed_factor: float = .25):
        if not isinstance(model, HumanBehaviour):
            raise TypeError("model must implement HumanBehaviour")
        if type(dt_ns) is not int or dt_ns <= 0:
            raise ValueError("dt_ns must be a positive integer")
        lo = _positive(min_speed_factor, "min_speed_factor")
        if lo > 1:
            raise ValueError("min_speed_factor cannot exceed 1")
        self.model = model
        self._rng = KeyedRNG(seed)
        self.dt_ns = dt_ns
        self.min_speed_factor = lo
        self._tick = _tick(initial_tick)
        self._state = model.initialize()
        if self._state.agent_id != "human":
            raise ValueError("physical worker must be the human agent")
        # Episode-start availability is a keyed exogenous draw, not re-sampled
        # each tick or conditioned on policy decisions. Preserve configured absence.
        available = self._state.available and model.sample_availability(self._state, rng=self._rng, episode=0)
        self._state = model.advance(self._state, 0., work_fraction=0., workload=self._state.workload,
                                    available=available)
        self._active: _Attempt | None = None
        self._seen: set[tuple[str, int]] = set()
        self._records: list[dict[str, Any]] = []

    @property
    def state(self) -> LatentHumanState:
        """Private immutable state, for trusted orchestration only."""
        return self._state

    @property
    def available(self) -> bool:
        """Public reported availability channel for this synthetic worker."""
        return self._state.available

    @property
    def tick(self) -> int:
        return self._tick

    @property
    def active(self) -> bool:
        return self._active is not None

    def begin_attempt(self, task_id: str, attempt_number: int, nominal_duration_s: float, *, tick: int) -> None:
        if _tick(tick) != self._tick:
            raise ValueError("attempt must start at current authoritative tick")
        if self._active is not None or not self.available:
            raise ValueError("worker already active or unavailable")
        if type(task_id) is not str or not task_id.strip() or type(attempt_number) is not int or attempt_number < 1:
            raise ValueError("attempt needs task ID and positive attempt number")
        key = (task_id, attempt_number)
        if key in self._seen:
            raise ValueError("duplicate worker attempt")
        nominal = _positive(nominal_duration_s, "nominal_duration_s")
        sampled = self.model.sample_attempt(self._state, task_id, nominal, rng=self._rng, attempt=attempt_number)
        if not isinstance(sampled, HumanAttempt) or (sampled.agent_id, sampled.task_id, sampled.attempt) != ("human", *key):
            raise ValueError("worker model returned mismatched attempt")
        duration = _positive(sampled.duration_s, "sampled duration")
        _positive(sampled.duration_mean_s, "sampled duration mean")
        if (not math.isfinite(sampled.duration_sd_s) or sampled.duration_sd_s < 0 or
                not math.isfinite(sampled.error_probability) or not 0 <= sampled.error_probability <= 1 or
                type(sampled.error) is not bool):
            raise ValueError("worker model returned invalid private sample")
        pace = min(1., max(self.min_speed_factor, nominal / duration))
        self._active = _Attempt(sampled, nominal, pace, tick, self._state)
        self._seen.add(key)

    def speed_factor(self, safety_factor: float) -> float:
        """Use the stricter of the independent safety and worker reference caps.

        Zero is an explicit stop signal: callers cancel/hold instead of setting
        a zero factor on HumanMotion, whose motion generator requires > 0.
        A positive returned factor can be passed directly to set_speed_factor.
        """
        if (type(safety_factor) not in (int, float) or not math.isfinite(safety_factor)
                or not 0 <= safety_factor <= 1):
            raise ValueError("safety_factor must be in [0, 1]")
        pace = self._active.reference_factor if self._active is not None else 1.
        return min(float(safety_factor), pace) if self.available else 0.

    def advance_tick(self, *, tick: int, working: bool) -> None:
        if _tick(tick) != self._tick + 1:
            raise ValueError("worker requires exactly one authoritative physics tick")
        if type(working) is not bool or (working and (self._active is None or not self.available)):
            raise ValueError("work requires an available active attempt")
        # A prepared human execution tick (including native recipe dwell) is
        # classified as effort. Idle, coordinator-only verification and stopped
        # ticks recover fatigue. This is an explicit synthetic workload model.
        self._state = self.model.advance(self._state, self.dt_ns / 1e9,
                                         work_fraction=float(working), workload=float(working))
        self._tick = tick
        if working:
            self._active.working_ticks += 1

    def end_attempt(self, task_id: str, attempt_number: int, *, tick: int, success: bool) -> None:
        if _tick(tick) != self._tick or type(success) is not bool:
            raise ValueError("attempt requires current tick and actual boolean outcome")
        record = self._active
        if record is None or (record.sampled.task_id, record.sampled.attempt) != (task_id, attempt_number):
            raise ValueError("outcome does not match active worker attempt")
        if success and (record.working_ticks == 0 or tick <= record.started_tick):
            raise ValueError("success requires actual elapsed physical execution")
        if success and record.working_ticks:
            # One practice credit per physically verified success, with zero
            # elapsed time so no extra fatigue/recovery interval is invented.
            self._state = self.model.advance(self._state, 0., work_fraction=1.,
                                             workload=self._state.workload, skill_gain=1.)
        self._records.append({
            "task_id": task_id, "attempt": attempt_number,
            "started_tick": record.started_tick, "completed_tick": tick,
            "working_ticks": record.working_ticks,
            "actual_elapsed_s": (tick-record.started_tick)*self.dt_ns/1e9,
            "actual_success": success,
            "model_id": self.model.model_id, "model_version": self.model.version,
            "nominal_duration_s": record.nominal_duration_s,
            "worker_reference_factor": record.reference_factor,
            "private_sample": asdict(record.sampled), "private_start_state": asdict(record.start_state),
            "private_end_state": asdict(self._state),
            # Bernoulli errors are a model diagnostic only until fault-specific
            # physically grounded injection/recovery is separately implemented.
            "sampled_error_applied": False,
        })
        self._active = None

    def private_records(self) -> list[dict[str, Any]]:
        """Completed private traces for offline evaluation; never pass to a policy."""
        from copy import deepcopy
        return deepcopy(self._records)
