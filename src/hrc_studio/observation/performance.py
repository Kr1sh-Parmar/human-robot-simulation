"""Causal task outcome sensing and Bayesian performance belief updates.

Only trusted, completed attempt outcome reports enter this channel. No private
worker capability, latent state, future random draw or planned actual duration
is passed to the estimator.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Iterable
from ..core import (AgentObservation, TaskObservation, Observation, ObservedFeature,
                    ObservationChannel, ObservationGate, KeyedRNG, Belief, PerformanceBelief)

_ID = re.compile(r"[A-Za-z0-9_-]+\Z")


def _id(value: str) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("sensor IDs must contain letters, numbers, underscore or dash")
    return value


@dataclass(frozen=True, slots=True)
class OutcomeReport:
    agent: str
    task: str
    attempt: int
    completed_tick: int
    duration_s: float
    success: bool

    def __post_init__(self):
        _id(self.agent); _id(self.task)
        if type(self.attempt) is not int or self.attempt < 1:
            raise ValueError("attempt must be a positive integer")
        if type(self.completed_tick) is not int or self.completed_tick < 0:
            raise ValueError("completed tick must be nonnegative")
        if type(self.duration_s) not in (int, float) or not math.isfinite(self.duration_s) or self.duration_s <= 0:
            raise ValueError("duration must be finite and positive")
        if type(self.success) is not bool:
            raise ValueError("success must be boolean")

    @property
    def key(self): return self.agent, self.task, self.attempt


@dataclass(frozen=True, slots=True)
class SensorConfig:
    delay_ticks: int = 0
    missing_probability: float = 0.0
    duration_noise_log_sd: float = 0.0

    def __post_init__(self):
        if type(self.delay_ticks) is not int or self.delay_ticks < 0:
            raise ValueError("delay must be nonnegative integer")
        if not math.isfinite(self.missing_probability) or not 0 <= self.missing_probability <= 1:
            raise ValueError("missing probability outside [0,1]")
        if not math.isfinite(self.duration_noise_log_sd) or not 0 <= self.duration_noise_log_sd <= 2:
            raise ValueError("duration noise outside [0,2]")


class OutcomeSensor:
    """Delay/drop whole reports; measure duration with keyed multiplicative noise.

    Historical reports remain in delivered observations for deterministic
    idempotent assimilation. Intended for bounded task episodes.
    """
    def __init__(self, agents: Iterable[str], tasks: Iterable[str], *,
                 dt_ns: int, seed: int, config: SensorConfig = SensorConfig()):
        self.agents = tuple(map(_id, agents)); self.tasks = tuple(map(_id, tasks))
        if len(set(self.agents)) != len(self.agents) or len(set(self.tasks)) != len(self.tasks):
            raise ValueError("duplicate sensor IDs")
        if type(dt_ns) is not int or dt_ns <= 0:
            raise ValueError("invalid timestep")
        self.dt_ns = dt_ns
        self._rng, self.config = KeyedRNG(seed), config
        self._records = {}
        self._last_tick = -1

    def submit(self, report: OutcomeReport, *, now_tick: int):
        if type(report) is not OutcomeReport or type(now_tick) is not int or now_tick < self._last_tick:
            raise ValueError("invalid or noncausal report submission")
        if report.completed_tick != now_tick:
            raise ValueError("report must be submitted at completion tick")
        if report.agent not in self.agents or report.task not in self.tasks:
            raise ValueError("undeclared report source")
        if report.key in self._records:
            raise ValueError("duplicate outcome report")
        stream = self._rng.stream("outcome-sensor-v1", *report.key)
        if stream.random() < self.config.missing_probability:
            self._records[report.key] = None
        else:
            value = report.duration_s * math.exp(stream.gauss(0, self.config.duration_noise_log_sd))
            self._records[report.key] = (report.completed_tick + self.config.delay_ticks,
                                         report.completed_tick, value, report.success)
        self._last_tick = now_tick

    def observe(self, tick: int, agents: tuple[AgentObservation, ...] = (),
                tasks: tuple[TaskObservation, ...] = ()) -> Observation:
        if type(tick) is not int or tick < max(0, self._last_tick):
            raise ValueError("observation time cannot move backwards")
        features = []
        for (agent, task, attempt), value in sorted(self._records.items()):
            if value is None or value[0] > tick:
                continue
            _, measured, duration, success = value
            prefix = f"outcome.{agent}.{task}.{attempt}"
            features.extend((ObservedFeature(prefix + ".duration", duration, measured, "s"),
                             ObservedFeature(prefix + ".success", success, measured, "1")))
        observation = Observation(tick, tick*self.dt_ns, agents, tasks, tuple(features))
        gate = ObservationGate(self.agents, self.tasks,
            ("available", "busy", "active_task", "progress", "observed_end_effector_m"),
            tuple(ObservationChannel(f.name, f.unit, "completed attempt outcome") for f in features))
        self._last_tick = tick
        return gate.validate(observation)


@dataclass(frozen=True, slots=True)
class PerformancePrior:
    agent: str
    task: str
    median_s: float
    log_observation_sd: float = 0.30
    log_mean_sd: float = 0.35
    failure_alpha: float = 1.
    success_beta: float = 9.

    def __post_init__(self):
        _id(self.agent); _id(self.task)
        for value in (self.median_s,self.log_observation_sd,self.log_mean_sd,self.failure_alpha,self.success_beta):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("performance prior parameters must be positive finite")


class BayesianPerformanceEstimator:
    """Normal prior for log duration mean (known observation variance);
    Beta prior for failure rate. Prediction integrates posterior mean uncertainty.
    """
    def __init__(self, priors: Iterable[PerformancePrior], *, duration_mode: str = "all_attempts"):
        if duration_mode not in ("all_attempts", "successful_only"):
            raise ValueError("unknown duration observation mode")
        self.duration_mode = duration_mode
        self._model_id = "bayes-performance-v1" if duration_mode == "all_attempts" else "bayes-performance-success-v2"
        priors = tuple(priors)
        self._prior = {(p.agent,p.task):p for p in priors}
        if not priors or len(self._prior) != len(priors):
            raise ValueError("priors must be nonempty and unique")
        self._seen = {}
        self._stats = {key:[0, 0., 0, 0] for key in self._prior}
        self._tick = -1

    def update(self, observation: Observation) -> Belief:
        if type(observation) is not Observation or observation.tick < self._tick:
            raise ValueError("estimator requires causal public observations")
        grouped = {}
        for feature in observation.features:
            split = feature.name.split(".")
            if len(split) != 5 or split[0] != "outcome":
                raise ValueError("unsupported observation feature")
            _,agent,task,attempt,name = split
            if not attempt.isdigit() or int(attempt) < 1 or (agent,task) not in self._prior:
                raise ValueError("unrecognized performance source")
            if name not in {"duration","success"}:
                raise ValueError("unsupported outcome channel")
            grouped.setdefault((agent,task,int(attempt)),{})[name]=feature
        pending = []
        for key, channels in grouped.items():
            if set(channels) != {"duration","success"}:
                raise ValueError("partial outcome bundle")
            duration, success = channels["duration"],channels["success"]
            if duration.unit != "s" or success.unit != "1" or duration.observed_tick != success.observed_tick:
                raise ValueError("invalid outcome bundle")
            if type(duration.value) not in (int,float) or duration.value <= 0 or not math.isfinite(duration.value) or type(success.value) is not bool:
                raise ValueError("invalid measured duration or outcome")
            record = (duration.value,success.value,duration.observed_tick)
            if key in self._seen:
                if record != self._seen[key]:
                    raise ValueError("previous observation changed retroactively")
                continue
            pending.append((key,record))
        for key, record in pending:
            self._seen[key] = record
            stats = self._stats[key[:2]]
            # A stopped/failed attempt is not a measured successful task
            # duration. Retain its outcome in the Beta failure count, but
            # optionally leave completion-time moments unchanged. This is a
            # sensitivity model, not a full conditional time-to-failure model.
            if record[1] or self.duration_mode == "all_attempts":
                stats[0] += 1
                stats[1] += math.log(record[0])
            stats[2] += int(not record[1])
            stats[3] += 1
        self._tick = observation.tick
        estimates = []
        for key, p in sorted(self._prior.items()):
            n, total, errors, attempts = self._stats[key]
            prior_precision = 1/p.log_mean_sd**2
            precision = prior_precision + n/p.log_observation_sd**2
            posterior_mean = (math.log(p.median_s)*prior_precision + total/p.log_observation_sd**2)/precision
            predictive_var = p.log_observation_sd**2 + 1/precision
            mean = math.exp(posterior_mean + predictive_var/2)
            sd = mean * math.sqrt(math.expm1(predictive_var))
            failure = (p.failure_alpha+errors)/(p.failure_alpha+p.success_beta+attempts)
            estimates.append(PerformanceBelief(*key,mean,sd,failure))
        return Belief(observation.tick,self._model_id,tuple(estimates))

def prior_from_timing_fit(fit, agent: str, task: str, nominal_duration_s: float, *,
                          failure_alpha: float = 1., success_beta: float = 9.) -> PerformancePrior:
    """Transfer a fitted tempo-proxy distribution onto declared nominal task time.

    The public Grab-to-R1 timing feature can include waiting. It informs relative
    timing variation, not task-specific empirical duration or human error rates.
    Error prior remains an explicit synthetic assumption.
    """
    from ..human.calibration import TimingFit
    if not isinstance(fit, TimingFit):
        raise TypeError("expected a fitted TimingFit")
    if not math.isfinite(nominal_duration_s) or nominal_duration_s <= 0:
        raise ValueError("nominal duration must be positive")
    return PerformancePrior(agent,task,
        nominal_duration_s*math.exp(fit.mu)/fit.training_median_s,
        math.sqrt(fit.within_log_variance), math.sqrt(max(fit.between_log_variance,1e-8)),
        failure_alpha,success_beta)
