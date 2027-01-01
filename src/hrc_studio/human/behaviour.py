"""Replaceable worker-behaviour functions used only by trusted simulation code.

Timing calibration and synthetic human state are distinct. A sampled duration
is a modelled effort/time input; the physical executor independently verifies
completion. This module neither moves objects nor grants completion.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Protocol, runtime_checkable

from ..core.contracts import LatentHumanState
from ..core.rng import KeyedRNG
from ..registry import ModelRegistration, ModelRegistry
from .calibration import TimingFit


def _finite(value: float, name: str, minimum: float, maximum: float) -> None:
    if type(value) not in (float, int) or not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f"{name} outside [{minimum}, {maximum}]")


@dataclass(frozen=True, slots=True)
class BehaviourParameters:
    initial_fatigue: float = 0.10
    initial_workload: float = 0.0
    initial_skill: float = 0.80
    initial_available: bool = True
    fatigue_rate_s: float = 0.0015
    recovery_rate_s: float = 0.003
    learning_rate: float = 0.08
    fatigue_duration_gain: float = 0.60
    workload_duration_gain: float = 0.35
    novice_duration_gain: float = 0.80
    duration_cv: float = 0.18
    base_error_probability: float = 0.01
    fatigue_error_gain: float = 0.12
    workload_error_gain: float = 0.08
    novice_error_gain: float = 0.10
    absence_probability: float = 0.0

    def __post_init__(self):
        for name in (
            "initial_fatigue", "initial_workload", "initial_skill",
            "learning_rate", "base_error_probability", "fatigue_error_gain",
            "workload_error_gain", "novice_error_gain", "absence_probability",
        ):
            _finite(getattr(self, name), name, 0, 1)
        if type(self.initial_available) is not bool:
            raise ValueError("initial_available must be bool")
        for name in ("fatigue_rate_s", "recovery_rate_s"):
            _finite(getattr(self, name), name, 0, 1)
        for name in ("fatigue_duration_gain", "workload_duration_gain", "novice_duration_gain"):
            _finite(getattr(self, name), name, 0, 10)
        _finite(self.duration_cv, "duration_cv", 0, 2)

    @classmethod
    def from_dict(cls, raw: dict) -> BehaviourParameters:
        try:
            return cls(**raw)
        except (TypeError, AttributeError) as exc:
            raise ValueError("invalid behaviour parameters") from exc


@dataclass(frozen=True, slots=True)
class HumanAttempt:
    """Private draw, never put this object into policy-visible observations."""
    agent_id: str
    task_id: str
    attempt: int
    duration_s: float
    error: bool
    duration_mean_s: float
    duration_sd_s: float
    error_probability: float


@runtime_checkable
class HumanBehaviour(Protocol):
    model_id: str
    version: str
    def initialize(self, agent_id: str = "human") -> LatentHumanState: ...
    def advance(self, state: LatentHumanState, elapsed_s: float, *, work_fraction: float,
                workload: float, skill_gain: float = 0.0,
                available: bool | None = None) -> LatentHumanState: ...
    def sample_availability(self, state: LatentHumanState, *, rng: KeyedRNG,
                            episode: int) -> bool: ...
    def sample_attempt(self, state: LatentHumanState, task_id: str, base_duration_s: float, *,
                       rng: KeyedRNG, attempt: int) -> HumanAttempt: ...


class SyntheticWorkerModel:
    """State-in/state-out synthetic worker, with independent keyed draws."""
    model_id = "synthetic_worker"
    version = "1"

    def __init__(self, parameters: BehaviourParameters | None = None):
        if parameters is not None and not isinstance(parameters, BehaviourParameters):
            raise ValueError("parameters must be BehaviourParameters")
        self.parameters = parameters or BehaviourParameters()

    def _error_probability(self, fatigue: float, workload: float, skill: float) -> float:
        p = self.parameters
        return min(1.0, p.base_error_probability + p.fatigue_error_gain * fatigue
                   + p.workload_error_gain * workload + p.novice_error_gain * (1 - skill))

    def _state(self, agent_id: str, fatigue: float, workload: float, skill: float,
               available: bool) -> LatentHumanState:
        return LatentHumanState(agent_id, fatigue, workload, skill, available,
                                self._error_probability(fatigue, workload, skill))

    def initialize(self, agent_id: str = "human") -> LatentHumanState:
        p = self.parameters
        return self._state(agent_id, p.initial_fatigue, p.initial_workload, p.initial_skill,
                           p.initial_available)

    def advance(self, state: LatentHumanState, elapsed_s: float, *, work_fraction: float,
                workload: float, skill_gain: float = 0.0,
                available: bool | None = None) -> LatentHumanState:
        """Exact bounded fatigue evolution for constant demand over an interval.

        dF/dt = a(1-F)-bF, a=work_fraction*fatigue_rate*(1+workload),
        b=(1-work_fraction)*recovery_rate. Skill increases only on declared
        practice credit (per successful episode/task), never on wall time.
        Availability is an explicitly supplied disturbance/schedule state.
        """
        _finite(elapsed_s, "elapsed_s", 0, 1e9)
        _finite(work_fraction, "work_fraction", 0, 1)
        _finite(workload, "workload", 0, 1)
        _finite(skill_gain, "skill_gain", 0, 1)
        if available is not None and type(available) is not bool:
            raise ValueError("available must be bool or None")
        now_available = state.available if available is None else available
        if not now_available and work_fraction > 0:
            raise ValueError("unavailable worker cannot perform work")
        if skill_gain and (not now_available or not work_fraction):
            raise ValueError("practice credit requires actual available work")
        p = self.parameters
        accumulation = work_fraction * p.fatigue_rate_s * (1 + workload)
        recovery = (1 - work_fraction) * p.recovery_rate_s
        rate = accumulation + recovery
        if rate:
            equilibrium = accumulation / rate
            fatigue = equilibrium + (state.fatigue - equilibrium) * math.exp(-rate * elapsed_s)
        else:
            fatigue = state.fatigue
        skill = state.skill + (1 - state.skill) * p.learning_rate * skill_gain
        return self._state(state.agent_id, min(1., max(0., fatigue)), workload, skill, now_available)

    def sample_availability(self, state: LatentHumanState, *, rng: KeyedRNG,
                            episode: int) -> bool:
        """One keyed absence draw per caller-defined opportunity, not per tick."""
        if type(episode) is not int or episode < 0:
            raise ValueError("episode must be nonnegative integer")
        return rng.stream("worker.availability", state.agent_id, episode).random() >= self.parameters.absence_probability

    def duration_multiplier(self, state: LatentHumanState) -> float:
        p = self.parameters
        return (1 + p.fatigue_duration_gain * state.fatigue
                + p.workload_duration_gain * state.workload
                + p.novice_duration_gain * (1 - state.skill))

    def log_duration_parameters(self, state: LatentHumanState, base_duration_s: float) -> tuple[float, float]:
        _finite(base_duration_s, "base_duration_s", 1e-9, 1e6)
        mean = base_duration_s * self.duration_multiplier(state)
        variance = math.log1p(self.parameters.duration_cv ** 2)
        return math.log(mean) - variance / 2, variance

    def _draw_duration(self, state: LatentHumanState, task_id: str, attempt: int,
                       rng: KeyedRNG, mu: float, variance: float) -> float:
        return rng.stream("worker.duration", state.agent_id, task_id, attempt).lognormvariate(mu, math.sqrt(variance))

    def sample_attempt(self, state: LatentHumanState, task_id: str, base_duration_s: float, *,
                       rng: KeyedRNG, attempt: int) -> HumanAttempt:
        if not state.available:
            raise ValueError("worker unavailable")
        if type(task_id) is not str or not task_id.strip():
            raise ValueError("task_id must be nonempty")
        if type(attempt) is not int or attempt < 0:
            raise ValueError("attempt must be nonnegative integer")
        mu, variance = self.log_duration_parameters(state, base_duration_s)
        mean = math.exp(mu + variance / 2)
        sd = math.sqrt(math.expm1(variance) * math.exp(2 * mu + variance))
        duration = self._draw_duration(state, task_id, attempt, rng, mu, variance)
        probability = self._error_probability(state.fatigue, state.workload, state.skill)
        error = rng.stream("worker.error", state.agent_id, task_id, attempt).random() < probability
        return HumanAttempt(state.agent_id, task_id, attempt, duration, error, mean, sd, probability)


class EmpiricalTimingWorkerModel(SyntheticWorkerModel):
    """Synthetic states with a normalized public-data timing distribution.

    The training timing proxy's variability is carried over as a relative
    multiplier with a configurable nominal simulator task duration. No claim
    of absolute simulator task-time or psychological calibration is made.
    """
    model_id = "empirical_timing_worker"
    version = "1"

    def __init__(self, fit: TimingFit, parameters: BehaviourParameters | None = None):
        super().__init__(parameters)
        if not isinstance(fit, TimingFit):
            raise ValueError("empirical timing model requires TimingFit")
        self.fit = fit

    def log_duration_parameters(self, state: LatentHumanState, base_duration_s: float) -> tuple[float, float]:
        _finite(base_duration_s, "base_duration_s", 1e-9, 1e6)
        mu, variance = self.fit.log_predictive()
        scale = base_duration_s * self.duration_multiplier(state) / self.fit.training_median_s
        return mu + math.log(scale), variance

    def _draw_duration(self, state: LatentHumanState, task_id: str, attempt: int,
                       rng: KeyedRNG, mu: float, variance: float) -> float:
        # One reproducible private random intercept per simulated worker/run.
        # The task-specific residual stream is independent of it and of errors.
        # Mean and SD returned in HumanAttempt are prior marginal moments.
        effect = rng.stream("worker.timing_effect", state.agent_id).gauss(
            0., math.sqrt(self.fit.between_log_variance))
        residual = rng.stream("worker.duration", state.agent_id, task_id, attempt).gauss(
            0., math.sqrt(self.fit.within_log_variance))
        return math.exp(mu + effect + residual)


def register_worker_models(registry: ModelRegistry) -> None:
    """Register both trusted factories by explicit version. Config dictates swap."""
    def synthetic(raw):
        return SyntheticWorkerModel(BehaviourParameters.from_dict(raw))

    def empirical(raw):
        if set(raw) - {"fit", "behaviour"} or "fit" not in raw:
            raise ValueError("empirical parameters require fit and optional behaviour")
        return EmpiricalTimingWorkerModel(
            TimingFit.from_dict(raw["fit"]),
            BehaviourParameters.from_dict(raw.get("behaviour", {})),
        )

    registry.register(ModelRegistration("human_behaviour", SyntheticWorkerModel.model_id,
                                        SyntheticWorkerModel.version, synthetic,
                                        lambda raw: synthetic(raw), output_units="s"))
    registry.register(ModelRegistration("human_behaviour", EmpiricalTimingWorkerModel.model_id,
                                        EmpiricalTimingWorkerModel.version, empirical,
                                        lambda raw: empirical(raw), output_units="s"))
