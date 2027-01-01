"""Bounded two-attempt lookahead over public predictive beliefs.

The horizon is one currently feasible dispatch plus, conditional on observing
failure, at most one same-task backup from the *current* feasible mask. This is
an idealized recovery forecast, not future admission, multi-task scheduling,
physical certification, or a clairvoyant rollout. Every subsequent dispatch
still requires a fresh trusted mask and new observations/beliefs.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from ..core.contracts import (
    ActionCandidate, ActionEvaluation, Belief, Decision, Observation,
    PerformanceBelief, require_name, require_number, require_unique,
)
from .baselines import _dispatch, _policy_inputs, _wait
from .risk import (
    RiskSensitivePolicy, RiskSummary, WeightedLoss, duration_distribution,
    predictive_loss_distribution, score_distribution,
)


def retry_loss_distribution(
    first: PerformanceBelief,
    backup: PerformanceBelief | None = None,
    *,
    duration_scale_s: float = 1.,
    failure_penalty_s: float = 10.,
    recovery_overhead_s: float = 0.,
    reassign_overhead_s: float = 0.,
) -> tuple[WeightedLoss, ...]:
    """Enumerate the exact joint loss of at most two attempts at one task.

    Success: first duration. Failure: first duration + per-failure cost, plus
    (only if a backup is planned) recovery/reassignment time and the backup's
    duration and per-failure cost. All divided by the same scale. Each duration
    approximates its public mean/SD; durations and Bernoulli failure variables
    are independent within a stage and between stages. Conditional on actual
    safe recovery, the backup forecast is held at the currently available
    belief. No forecast is claimed to model changes to pose or competence.
    """
    for name, number in (("duration_scale_s", duration_scale_s),
                         ("failure_penalty_s", failure_penalty_s),
                         ("recovery_overhead_s", recovery_overhead_s),
                         ("reassign_overhead_s", reassign_overhead_s)):
        require_number(number, name)
    if duration_scale_s <= 0. or min(failure_penalty_s, recovery_overhead_s, reassign_overhead_s) < 0.:
        raise ValueError("positive duration scale and nonnegative cost terms required")
    if type(first) is not PerformanceBelief or (backup is not None and type(backup) is not PerformanceBelief):
        raise ValueError("public PerformanceBelief values required")
    if backup is not None and first.task_id != backup.task_id:
        raise ValueError("backup must target the same task")
    if backup is None or first.failure_probability == 0.:
        return predictive_loss_distribution(first, duration_scale_s=duration_scale_s,
                                            failure_penalty_s=failure_penalty_s)

    # Keep branch arithmetic in seconds and normalize exactly once. There are
    # at most 2 success atoms + 2*2*2 first-failure/backup atoms.
    backup_law = predictive_loss_distribution(backup, duration_scale_s=1.,
                                              failure_penalty_s=failure_penalty_s)
    recovery = recovery_overhead_s + (reassign_overhead_s if first.agent_id != backup.agent_id else 0.)
    p_fail = first.failure_probability
    atoms: list[WeightedLoss] = []
    for duration in duration_distribution(first.duration_mean_s, first.duration_sd_s):
        mass = duration.probability * (1. - p_fail)
        if mass > 0.:
            atoms.append(WeightedLoss(duration.loss / duration_scale_s, mass))
        for second in backup_law:
            mass = duration.probability * p_fail * second.probability
            if mass > 0.:
                total_s = duration.loss + failure_penalty_s + recovery + second.loss
                atoms.append(WeightedLoss(total_s / duration_scale_s, mass))
    return tuple(atoms)


@dataclass(frozen=True, slots=True)
class RetryPlan:
    """Audit record for one first/backup branch pairing; not an authorization."""
    action_id: str
    backup_action_id: str | None
    risk: RiskSummary
    unresolved_probability: float
    law: tuple[WeightedLoss, ...]


@dataclass(frozen=True, slots=True)
class LookaheadTrace:
    """All valid branch pairings for every scoreable currently admitted dispatch."""
    plans: tuple[RetryPlan, ...]
    preferred: tuple[RetryPlan, ...]
    missing_estimates: int
    invalid_estimates: int
    unavailable_retry_context: tuple[str, ...]
    invalid_backup_plans: int


def _best(plans):
    """Numerical ties use stable first then backup IDs, independent of input order."""
    minimum = min(plan.risk.score for plan in plans)
    return min((plan for plan in plans if math.isclose(plan.risk.score, minimum, rel_tol=1e-12, abs_tol=1e-12)),
               key=lambda plan: (plan.action_id, plan.backup_action_id or ""))


@dataclass(frozen=True, slots=True)
class RetryLookaheadPolicy:
    """Minimize exact blended mean/CVaR of a bounded contingent retry plan.

    The caller supplies the known episode attempt budget as config data. With
    one attempt left or missing public attempt observation, reduce to the
    one-step risk policy. Backup options are considered only after a hypothetical
    failed first attempt, safe recovery and readmission. No presently infeasible
    alternative is presumed to become feasible. Neither plan nor backup is
    executable authorization; choose() emits only the first trusted candidate.
    """
    alpha: float = .9
    risk_weight: float = .5
    duration_scale_s: float = 1.
    failure_penalty_s: float = 10.
    recovery_overhead_s: float = 0.
    reassign_overhead_s: float = 0.
    max_attempts: int = 2

    def __post_init__(self):
        RiskSensitivePolicy(self.alpha, self.risk_weight, self.duration_scale_s, self.failure_penalty_s)
        for name in ("recovery_overhead_s", "reassign_overhead_s"):
            value = getattr(self, name)
            require_number(value, name)
            if value < 0.:
                raise ValueError(f"{name} must be nonnegative")
        if type(self.max_attempts) is not int or self.max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")

    @property
    def policy_id(self):
        return "retry_lookahead"

    def trace(self, observation: Observation, belief: Belief,
              candidates: tuple[ActionCandidate, ...]) -> LookaheadTrace:
        _policy_inputs(observation, belief)
        candidates = tuple(candidates)
        if any(type(candidate) is not ActionCandidate for candidate in candidates):
            raise ValueError("candidate input must contain ActionCandidate values")
        require_unique(tuple(candidate.action_id for candidate in candidates), "candidate IDs")
        estimates = {(estimate.agent_id, estimate.task_id): estimate for estimate in belief.estimates}
        task_observations = {task.task_id: task for task in observation.tasks}
        first_estimates = {}
        missing, invalid = 0, 0
        # Validate each one-stage law in isolation before offering it as a
        # possible future backup. Unscoreable alternatives stay in the mask.
        for candidate in sorted(candidates, key=lambda c: c.action_id):
            if not candidate.feasible or not _dispatch(candidate):
                continue
            estimate = estimates.get((candidate.executor_id, candidate.task_id))
            if estimate is None:
                missing += 1
                continue
            try:
                distribution = retry_loss_distribution(estimate, **self._costs())
                risk = score_distribution(distribution, self.alpha, self.risk_weight)
                one = RetryPlan(candidate.action_id, None, risk, estimate.failure_probability, distribution)
            except (ValueError, OverflowError):
                invalid += 1
                continue
            first_estimates[candidate.action_id] = (candidate, estimate, one)
        all_plans: list[RetryPlan] = []
        preferred: list[RetryPlan] = []
        unknown_context: list[str] = []
        invalid_backups = 0
        for first, first_estimate, one in first_estimates.values():
            task = task_observations.get(first.task_id)
            # TaskObservation.attempt counts prior dispatches. A candidate on
            # count n is attempt n+1; a second attempt uses n+2.
            retry_context = task is not None and task.status == "pending"
            if not retry_context:
                unknown_context.append(first.action_id)
            can_retry = retry_context and task.attempt + 2 <= self.max_attempts
            options: list[RetryPlan] = []
            if can_retry and first_estimate.failure_probability > 0.:
                for backup, backup_estimate, _ in first_estimates.values():
                    if backup.task_id != first.task_id:
                        continue
                    try:
                        distribution = retry_loss_distribution(first_estimate, backup_estimate, **self._costs())
                        risk = score_distribution(distribution, self.alpha, self.risk_weight)
                        options.append(RetryPlan(first.action_id, backup.action_id, risk,
                                                 first_estimate.failure_probability * backup_estimate.failure_probability,
                                                 distribution))
                    except (ValueError, OverflowError):
                        invalid_backups += 1
                if not options:
                    # Never make a broken backup forecast look attractive by
                    # replacing mandatory modeled recovery with a cheaper one-step
                    # objective. Keep this first action unscored.
                    continue
            else:
                options.append(one)
            all_plans.extend(options)
            preferred.append(_best(options))
        return LookaheadTrace(tuple(all_plans), tuple(preferred), missing, invalid,
                              tuple(unknown_context), invalid_backups)

    def _costs(self):
        return dict(duration_scale_s=self.duration_scale_s, failure_penalty_s=self.failure_penalty_s,
                    recovery_overhead_s=self.recovery_overhead_s, reassign_overhead_s=self.reassign_overhead_s)

    def choose(self, observation: Observation, belief: Belief,
               candidates: tuple[ActionCandidate, ...], leader_id: str) -> Decision:
        require_name(leader_id, "leader_id")
        candidates = tuple(candidates)
        trace = self.trace(observation, belief, candidates)
        preferred = {plan.action_id: plan for plan in trace.preferred}
        evaluations = []
        waits = []
        for candidate in sorted(candidates, key=lambda c: c.action_id):
            plan = preferred.get(candidate.action_id)
            evaluations.append(ActionEvaluation(candidate) if plan is None else ActionEvaluation(
                candidate, plan.risk.mean, plan.risk.cvar, plan.risk.score))
            if candidate.feasible and _wait(candidate):
                waits.append(candidate.action_id)
        if preferred:
            chosen = _best(tuple(preferred.values()))
            selected = chosen.action_id
            reason = ("minimum_two_attempt_risk" if chosen.backup_action_id is not None
                      else "minimum_one_attempt_risk")
        else:
            selected = min(waits) if waits else None
            reason = "no_scored_dispatch" if (trace.missing_estimates or trace.invalid_estimates or trace.invalid_backup_plans) else "no_feasible_dispatch"
            reason += ";wait" if selected is not None else ";no_action"
        # Structured trace() exposes complete branch distributions. The
        # contract-compatible Decision reason retains each preferred backup ID.
        # repr(tuple) makes IDs containing punctuation unambiguous.
        reason += ";backup_plans=" + repr(tuple((p.action_id, p.backup_action_id) for p in trace.preferred))
        if trace.missing_estimates:
            reason += f";missing_estimates={trace.missing_estimates}"
        if trace.invalid_estimates:
            reason += f";invalid_estimates={trace.invalid_estimates}"
        if trace.invalid_backup_plans:
            reason += f";invalid_backup_plans={trace.invalid_backup_plans}"
        if trace.unavailable_retry_context:
            reason += f";unavailable_retry_context={trace.unavailable_retry_context!r}"
        return Decision(observation.tick, self.policy_id, leader_id, selected, tuple(evaluations), reason)


def register_lookahead_policy(registry) -> None:
    """Install the independent v1 lookahead allocation plugin."""
    from ..registry import ModelRegistration

    def factory(params):
        return RetryLookaheadPolicy(**params)

    def validate(params):
        factory(params)

    registry.register(ModelRegistration("allocation", "retry_lookahead", "1", factory, validate,
                                        output_units="dimensionless"))
