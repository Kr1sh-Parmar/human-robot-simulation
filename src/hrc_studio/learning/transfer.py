"""Opt-in ML-to-Bayesian timing adjustment from *public* completed outcomes.

Learned proxy seconds are not simulator task seconds. Transfer uses bounded
relative performance only, with explicit cold neutrality, no outcome synthesis,
and no change to failure beliefs, feasibility, or physical safety. This is a
synthetic domain-transfer hypothesis, not a validated empirical inference.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Mapping

from ..core.contracts import Belief, Observation, require_number
from ..registry import ModelRegistration, ModelRegistry
from .timing_regression import RidgeTimingFit

MODEL_ID = "causal_timing_adjustment"
MODEL_VERSION = "1"
OBSERVATION_REQUIREMENT = "completed_outcome_duration_success"


def _clip(value: float, lower: float, upper: float) -> float:
    return min(upper, max(lower, value))


@dataclass(frozen=True, slots=True)
class AdjustmentEvidence:
    """Only public outcome-derived diagnostics. No private worker values."""
    model_sha256: str
    successful_human_samples: int
    history_clipped_samples: int
    mean_factor: float
    sd_factor: float
    applied: bool


@dataclass(frozen=True, slots=True)
class CausalTimingAdjustment:
    fit: RidgeTimingFit
    weight: float = .5
    history_ratio_min: float = .25
    history_ratio_max: float = 4.
    adjustment_min: float = .75
    adjustment_max: float = 1.25

    def __post_init__(self):
        if not isinstance(self.fit, RidgeTimingFit):
            raise ValueError("causal timing adjustment requires a trained RidgeTimingFit")
        for name in ("weight", "history_ratio_min", "history_ratio_max", "adjustment_min", "adjustment_max"):
            value = getattr(self, name)
            require_number(value, name)
            object.__setattr__(self, name, float(value))
        if not 0 <= self.weight <= 1:
            raise ValueError("weight outside [0,1]")
        # Explicit finite hard ranges prevent extreme uncalibrated transfers.
        if not .01 <= self.history_ratio_min <= 1 <= self.history_ratio_max <= 10:
            raise ValueError("history ratio range must contain 1 and lie within [.01,10]")
        if not .1 <= self.adjustment_min <= 1 <= self.adjustment_max <= 2:
            raise ValueError("adjustment range must contain 1 and lie within [.1,2]")
        try:
            scale = math.exp(self.fit.cold_fill_log_s)
            cold = self.fit.predict()
        except (OverflowError, ValueError) as exc:
            raise ValueError("unrepresentable trained proxy scale") from exc
        if not all(math.isfinite(v) and v > 0 for v in (scale*self.history_ratio_min,
                scale*self.history_ratio_max,cold.mean_s,cold.sd_s)):
            raise ValueError("unrepresentable trained proxy scale")

    def _history(self, observation: Observation, nominal: Mapping[tuple[str, str],float]):
        if type(observation) is not Observation:
            raise ValueError("public Observation required")
        grouped = {}
        for feature in observation.features:
            parts = feature.name.split(".")
            # Other-agent and unrelated permitted channels carry no timing signal
            # for this human predictor. Never infer from an active task or state.
            if parts[:2] != ["outcome", "human"]:
                continue
            if len(parts) != 5:
                raise ValueError("invalid human outcome channel")
            _, _, task, attempt, name = parts
            if not attempt.isascii() or not attempt.isdigit() or int(attempt) < 1 or not task:
                raise ValueError("invalid human outcome attempt")
            if name not in ("duration", "success"):
                raise ValueError("unrecognized human outcome channel")
            key = (task, int(attempt))
            fields = grouped.setdefault(key, {})
            if name in fields:
                raise ValueError("duplicate human outcome field")
            fields[name] = feature
        history = []
        for (task, attempt), fields in grouped.items():
            if set(fields) != {"duration", "success"}:
                raise ValueError("incomplete human outcome bundle")
            duration, success = fields["duration"], fields["success"]
            if (duration.unit != "s" or success.unit != "1" or duration.observed_tick != success.observed_tick or
                    duration.observed_tick > observation.tick or type(success.value) is not bool):
                raise ValueError("invalid human outcome bundle")
            require_number(duration.value, "observed duration")
            if duration.value <= 0:
                raise ValueError("observed duration must be positive")
            if (task,"human") not in nominal:
                raise ValueError("human outcome has no declared nominal task duration")
            reference = nominal[(task,"human")]
            require_number(reference, "nominal duration")
            if reference <= 0:
                raise ValueError("nominal duration must be positive")
            # Failure/cancellation attempts are not successful timing samples.
            if not success.value:
                continue
            ratio = duration.value/reference
            bounded = _clip(ratio,self.history_ratio_min,self.history_ratio_max)
            history.append((duration.observed_tick,task,attempt,bounded,bounded != ratio))
        # Sensor delivers outcomes cumulatively; rebuilding from immutable public
        # observations is idempotent, with explicit causal ordering and no cache.
        history.sort(key=lambda x: x[:3])
        proxy_scale = math.exp(self.fit.cold_fill_log_s)
        return tuple(x[3]*proxy_scale for x in history), sum(x[4] for x in history)

    def adjust_with_evidence(self, observation: Observation, baseline: Belief,
                             nominal: Mapping[tuple[str, str],float]) -> tuple[Belief, AdjustmentEvidence]:
        """Adjust only human duration moments of a freshly updated baseline.

        Normalized history receives the learned model's relative *change from
        its cold forecast*; multiplying Bayesian seconds by a dimensionless
        factor avoids confusing physical task and public proxy seconds.
        """
        if type(baseline) is not Belief or type(observation) is not Observation or baseline.tick != observation.tick:
            raise ValueError("same-tick public observation and Bayesian belief required")
        if baseline.model_id not in ("bayes-performance-v1", "bayes-performance-success-v2"):
            raise ValueError("adjustment requires fresh Bayesian belief, not previously adjusted belief")
        for b in baseline.estimates:
            if b.agent_id == "human":
                reference = nominal.get((b.task_id,"human"))
                require_number(reference, "nominal duration")
                if reference <= 0:
                    raise ValueError("nominal duration must be positive")
        history, clipped = self._history(observation, nominal)
        if not history or self.weight == 0:
            return baseline,AdjustmentEvidence(self.fit.fingerprint,len(history),clipped,1.,1.,False)
        cold, conditional = self.fit.predict(), self.fit.predict(history)
        # Blended, bounded factors are heuristic domain transfer; the two
        # models do not constitute independent likelihoods.
        def factor(new, old):
            return _clip(1+self.weight*(new/old-1), self.adjustment_min,self.adjustment_max)
        m_factor = factor(conditional.mean_s,cold.mean_s)
        s_factor = factor(conditional.sd_s,cold.sd_s)
        adjusted = tuple(replace(b,duration_mean_s=b.duration_mean_s*m_factor,
                    duration_sd_s=b.duration_sd_s*s_factor) if b.agent_id == "human" else b for b in baseline.estimates)
        updated = Belief(baseline.tick, baseline.model_id+"+ridge-proxy-v1", adjusted)
        return updated,AdjustmentEvidence(self.fit.fingerprint,len(history),clipped,m_factor,s_factor,True)

    def adjust(self, observation: Observation, baseline: Belief,
               nominal: Mapping[tuple[str, str],float]) -> Belief:
        return self.adjust_with_evidence(observation,baseline,nominal)[0]


def register_causal_timing_adjustment(registry: ModelRegistry):
    """Trusted factory accepting data-only artifact and optional bounded knobs."""
    def factory(raw):
        allowed = {"artifact", "weight", "history_ratio_min", "history_ratio_max", "adjustment_min", "adjustment_max"}
        if not isinstance(raw,dict) or "artifact" not in raw or set(raw)-allowed:
            raise ValueError("invalid causal timing adjustment parameters")
        params = dict(raw)
        fit = RidgeTimingFit.from_dict(params.pop("artifact"))
        return CausalTimingAdjustment(fit,**params)

    registry.register(ModelRegistration("predictor", MODEL_ID, MODEL_VERSION, factory,
        lambda raw: factory(raw), (OBSERVATION_REQUIREMENT,), "dimensionless"))

