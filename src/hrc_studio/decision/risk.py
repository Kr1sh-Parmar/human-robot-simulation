"""Finite-distribution risk-sensitive allocation (Phase 6B component).

Moment-matched two-point duration plus independent Bernoulli failure forms a
transparent predictive surrogate. Fractional upper-tail CVaR is computed
exactly for that finite distribution. This is local action ranking; it does
not optimize future schedules, estimate causal beliefs, or certify safety.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from ..core.contracts import (
    ActionCandidate, ActionEvaluation, Belief, Decision, Observation,
    PerformanceBelief, require_name, require_number, require_probability,
    require_unique,
)
from .baselines import _dispatch, _policy_inputs, _wait


@dataclass(frozen=True, slots=True)
class WeightedLoss:
    loss: float
    probability: float

    def __post_init__(self):
        require_number(self.loss, "loss")
        require_probability(self.probability, "probability")
        object.__setattr__(self, "loss", float(self.loss))
        object.__setattr__(self, "probability", float(self.probability))


@dataclass(frozen=True, slots=True)
class RiskSummary:
    mean: float
    cvar: float
    score: float


def _normalized_distribution(outcomes):
    items = tuple(outcomes)
    if not items or any(type(item) is not WeightedLoss for item in items):
        raise ValueError("nonempty WeightedLoss distribution required")
    total = math.fsum(item.probability for item in items)
    if not math.isclose(total, 1., abs_tol=1e-10, rel_tol=0.):
        raise ValueError("loss probabilities must sum to one")
    return tuple((item.loss, item.probability / total) for item in items if item.probability > 0.)


def weighted_upper_cvar(outcomes, alpha: float = .9) -> float:
    """Average of the largest (1-alpha) mass; split a boundary atom as needed.

    For alpha=0 returns the mean. Loss of any finite sign is permitted, making
    the function reusable for user-defined finite objective distributions.
    """
    require_number(alpha, "alpha")
    if not 0. <= alpha < 1.:
        raise ValueError("alpha must be in [0, 1)")
    items = _normalized_distribution(outcomes)
    tail = 1. - alpha
    remaining = tail
    pieces = []
    for loss, probability in sorted(items, reverse=True):
        take = min(remaining, probability)
        if take > 0:
            # Dividing each mass by tail first avoids large scaling of sums.
            pieces.append(loss * (take / tail))
            remaining -= take
        if remaining <= 0.:
            break
    return math.fsum(pieces)


def duration_distribution(mean_s: float, sd_s: float) -> tuple[WeightedLoss, ...]:
    """Construct nonnegative duration distribution matching two input moments.

    If mean >= sd, support = mean ± sd at probabilities 0.5 each. If sd > mean
    > 0, support includes zero and mean + sd^2/mean. With a mean of zero only
    the degenerate zero distribution is physically possible.
    """
    require_number(mean_s, "duration mean")
    require_number(sd_s, "duration SD")
    if mean_s < 0. or sd_s < 0.:
        raise ValueError("duration moments must be nonnegative")
    if sd_s == 0.:
        return (WeightedLoss(mean_s, 1.),)
    if mean_s == 0.:
        raise ValueError("positive duration SD with zero mean is impossible for nonnegative duration")
    if sd_s <= mean_s:
        return (WeightedLoss(mean_s - sd_s, .5), WeightedLoss(mean_s + sd_s, .5))
    ratio = sd_s / mean_s
    upper = mean_s + sd_s * ratio
    if not math.isfinite(upper):
        raise ValueError("duration moment approximation overflow")
    # mean/upper is numerically stable versus square-ratio probability.
    p_upper = mean_s / upper
    return (WeightedLoss(0., 1. - p_upper), WeightedLoss(upper, p_upper))


def predictive_loss_distribution(
    belief: PerformanceBelief,
    *,
    duration_scale_s: float = 1.0,
    failure_penalty_s: float = 10.0,
) -> tuple[WeightedLoss, ...]:
    """Product model of duration and independent Bernoulli failure.

    L = (duration + failure_penalty_s * failure_indicator) / duration_scale_s.
    Failure cost and time are fixed experimental settings. Independence is
    an approximation to be challenged in later model sensitivity experiments.
    """
    if type(belief) is not PerformanceBelief:
        raise ValueError("PerformanceBelief required")
    require_number(duration_scale_s, "duration_scale_s")
    require_number(failure_penalty_s, "failure_penalty_s")
    if duration_scale_s <= 0. or failure_penalty_s < 0.:
        raise ValueError("duration scale must be positive and failure penalty nonnegative")
    p = belief.failure_probability
    outcomes = [
        WeightedLoss((duration.loss + failure_penalty_s * failed) / duration_scale_s,
                     duration.probability * probability)
        for duration in duration_distribution(belief.duration_mean_s, belief.duration_sd_s)
        for failed, probability in ((0, 1. - p), (1, p))
        if duration.probability * probability > 0.
    ]
    return tuple(outcomes)


def score_distribution(outcomes, alpha: float = .9, risk_weight: float = .5) -> RiskSummary:
    require_probability(risk_weight, "risk_weight")
    items = tuple(outcomes)
    mean = math.fsum(loss * probability for loss, probability in _normalized_distribution(items))
    cvar = weighted_upper_cvar(items, alpha)
    score = (1. - risk_weight) * mean + risk_weight * cvar
    return RiskSummary(mean, cvar, score)


@dataclass(frozen=True, slots=True)
class RiskSensitivePolicy:
    """Choose a single feasible assignment by finite-distribution risk loss."""
    alpha: float = .9
    risk_weight: float = .5
    duration_scale_s: float = 1.0
    failure_penalty_s: float = 10.0

    def __post_init__(self):
        require_number(self.alpha, "alpha")
        if not 0. <= self.alpha < 1.:
            raise ValueError("alpha must be in [0, 1)")
        require_probability(self.risk_weight, "risk_weight")
        for key in ("duration_scale_s", "failure_penalty_s"):
            require_number(getattr(self, key), key)
        if self.duration_scale_s <= 0. or self.failure_penalty_s < 0.:
            raise ValueError("duration scale must be positive and failure penalty nonnegative")

    @property
    def policy_id(self) -> str:
        return "risk_sensitive"

    def choose(self, observation: Observation, belief: Belief,
               candidates: tuple[ActionCandidate, ...], leader_id: str) -> Decision:
        _policy_inputs(observation, belief)
        require_name(leader_id, "leader_id")
        candidates = tuple(candidates)
        if any(type(candidate) is not ActionCandidate for candidate in candidates):
            raise ValueError("candidate input must contain ActionCandidate values")
        require_unique(tuple(c.action_id for c in candidates), "candidate IDs")
        estimates = {(estimate.agent_id, estimate.task_id): estimate for estimate in belief.estimates}
        evaluations = []
        scored = []
        waits = []
        missing = 0
        invalid = 0
        for action in sorted(candidates, key=lambda c: c.action_id):
            estimate = estimates.get((action.executor_id, action.task_id))
            if action.feasible and _wait(action):
                waits.append(action.action_id)
            if not action.feasible or not _dispatch(action):
                evaluations.append(ActionEvaluation(action))
                continue
            if estimate is None:
                missing += 1
                evaluations.append(ActionEvaluation(action))
                continue
            try:
                summary = score_distribution(
                    predictive_loss_distribution(estimate, duration_scale_s=self.duration_scale_s,
                                                 failure_penalty_s=self.failure_penalty_s),
                    self.alpha, self.risk_weight)
                evaluation = ActionEvaluation(action, expected_loss=summary.mean,
                                              tail_loss=summary.cvar, score=summary.score)
            except (ValueError, OverflowError):
                # The public estimate may violate assumptions (e.g. mean zero
                # with positive SD); do not invent a score or change the mask.
                evaluations.append(ActionEvaluation(action))
                invalid += 1
                continue
            evaluations.append(evaluation)
            scored.append(evaluation)
        if scored:
            min_score = min(item.score for item in scored)
            # Numerically equivalent scores within documented 1e-12 tolerance
            # are resolved by action ID, independent of candidate order.
            selected = min(
                (item for item in scored if math.isclose(item.score, min_score, rel_tol=1e-12, abs_tol=1e-12)),
                key=lambda item: item.candidate.action_id)
            selected_id = selected.candidate.action_id
            reason = "minimum_finite_distribution_risk"
        else:
            selected_id = min(waits) if waits else None
            reason = "no_scored_dispatch" if missing or invalid else "no_feasible_dispatch"
            reason += ";wait" if selected_id is not None else ";no_action"
        if missing:
            reason += f";missing_estimates={missing}"
        if invalid:
            reason += f";invalid_estimates={invalid}"
        return Decision(observation.tick, self.policy_id, leader_id, selected_id,
                        tuple(evaluations), reason)


def register_risk_policy(registry):
    """Register the finite-distribution allocation policy, version '1'."""
    from ..registry import ModelRegistration

    def factory(params):
        return RiskSensitivePolicy(**params)

    def validate(params):
        factory(params)

    registry.register(ModelRegistration("allocation", "risk_sensitive", "1", factory, validate,
                                        output_units="dimensionless"))
