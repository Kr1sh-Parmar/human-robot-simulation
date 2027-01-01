"""Public-observation leadership proposals and auditable arbitration.

A leader decides which feasible action to propose; leader identity does not
constrain the task executor. The arbitration objective is separate from each
participant's allocation preferences. The human model is a synthetic proposal
model, not an empirical model of actual human choices.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

from ..core.contracts import (
    ActionCandidate, ActionEvaluation, AllocationPolicy, AuthoritySelection,
    Belief, Decision, Observation, require_name, require_number,
    require_probability, require_unique,
)
from .baselines import BaselinePolicy, NoAvailableLeaderError, _dispatch, _wait, _policy_inputs
from .risk import RiskSensitivePolicy

HUMAN, ROBOT = "human", "robot"
AUTHORITY_MODES = ("fixed_human", "fixed_robot", "shared", "adaptive")


def _candidate_tuple(candidates):
    values = tuple(candidates)
    if any(type(c) is not ActionCandidate for c in values):
        raise ValueError("authority candidates must be ActionCandidate values")
    require_unique(tuple(c.action_id for c in values), "candidate IDs")
    return tuple(sorted(values, key=lambda c: c.action_id))


@dataclass(frozen=True, slots=True)
class HumanProposalPolicy:
    """Synthetic human model with a configurable preference for self-assignment.

    Score is expected time plus failure penalty, minus preference in equivalent
    seconds for human execution, divided by scale. Negative preference is
    allowed to represent a preference for deferring work to the robot.
    """
    self_preference_s: float = 1.0
    failure_penalty_s: float = 10.0
    duration_scale_s: float = 1.0

    def __post_init__(self):
        for key in ("self_preference_s", "failure_penalty_s", "duration_scale_s"):
            require_number(getattr(self, key), key)
        if self.failure_penalty_s < 0 or self.duration_scale_s <= 0:
            raise ValueError("invalid human proposal scale or penalty")

    @property
    def policy_id(self):
        return "synthetic_human_proposal"

    def choose(self, observation, belief, candidates, leader_id=HUMAN):
        _policy_inputs(observation, belief)
        require_name(leader_id, "leader_id")
        candidates = _candidate_tuple(candidates)
        baseline = BaselinePolicy(
            "expected_loss", failure_penalty_s=self.failure_penalty_s,
            duration_scale_s=self.duration_scale_s,
        ).choose(observation, belief, candidates, leader_id)
        evaluations, scored, waits = [], [], []
        for item in baseline.evaluations:
            candidate = item.candidate
            if candidate.feasible and _dispatch(candidate) and item.expected_loss is not None:
                adjustment = self.self_preference_s / self.duration_scale_s if candidate.executor_id == HUMAN else 0.
                score = item.expected_loss - adjustment
                item = ActionEvaluation(candidate, item.expected_loss, score=score)
                scored.append(item)
            elif candidate.feasible and _wait(candidate):
                waits.append(candidate.action_id)
            evaluations.append(item)
        if scored:
            selected = min(scored, key=lambda e: (e.score, e.candidate.action_id)).candidate.action_id
            reason = "minimum_human_preference_adjusted_loss"
        else:
            selected = min(waits) if waits else None
            reason = "no_scored_dispatch;wait" if waits else "no_scored_dispatch;no_action"
        return Decision(observation.tick, self.policy_id, leader_id, selected, tuple(evaluations), reason)


@dataclass(frozen=True, slots=True)
class AuthorityProposal:
    """One leader's complete candidate trace plus common-objective evaluation."""
    leader_id: str
    available: bool
    decision: Decision | None
    expected_loss: float | None
    tail_loss: float | None
    common_score: float | None
    switch_cost: float
    adjusted_score: float | None
    reason: str


@dataclass(frozen=True, slots=True)
class ArbitrationResult:
    selection: AuthoritySelection
    decision: Decision
    proposals: tuple[AuthorityProposal, ...]
    common_evaluations: tuple[ActionEvaluation, ...]
    disagreement: bool
    switched: bool


def _verify_policy_result(result, candidates, leader_id, tick):
    """An injected policy may rank the mask, but cannot rewrite it."""
    if type(result) is not Decision or result.tick != tick or result.leader_id != leader_id:
        raise ValueError("allocation policy returned an invalid decision context")
    expected = {c.action_id: c for c in candidates}
    observed = {e.candidate.action_id: e.candidate for e in result.evaluations}
    if expected != observed:
        raise ValueError("allocation policy changed the trusted candidate mask")
    if result.selected_action_id is not None:
        action = expected[result.selected_action_id]
        if not action.feasible or not (_dispatch(action) or _wait(action)):
            raise ValueError("allocation policy selected unsupported or infeasible action")
    return result


@dataclass(frozen=True, slots=True)
class AuthorityArbiter:
    """Choose authority with a common finite-distribution risk objective.

    Fixed modes retain the requested available leader independently of scores.
    Shared mode asks both and accepts the best scored dispatch, including
    transfer cost. Adaptive mode additionally requires a strict improvement
    exceeding hysteresis when the incumbent has a scored dispatch. If both
    propose the same action, retain the incumbent where possible. If nobody
    proposes a scoreable dispatch, retain the incumbent or choose a deterministic
    available proposal with a wait, without fabricating a prediction.
    """
    mode: str = "adaptive"
    human_policy: AllocationPolicy = field(default_factory=HumanProposalPolicy)
    robot_policy: AllocationPolicy = field(default_factory=RiskSensitivePolicy)
    switch_cost_s: float = 0.5
    hysteresis_s: float = 0.25
    duration_scale_s: float = 1.
    failure_penalty_s: float = 10.
    risk_weight: float = 0.5
    alpha: float = 0.9

    def __post_init__(self):
        if self.mode not in AUTHORITY_MODES:
            raise ValueError("unknown authority mode")
        for key in ("switch_cost_s", "hysteresis_s", "duration_scale_s", "failure_penalty_s", "alpha"):
            require_number(getattr(self, key), key)
        require_probability(self.risk_weight, "risk_weight")
        if self.switch_cost_s < 0 or self.hysteresis_s < 0 or self.duration_scale_s <= 0 or self.failure_penalty_s < 0 or not 0 <= self.alpha < 1:
            raise ValueError("invalid authority costs, normalization or risk")
        for policy in (self.human_policy, self.robot_policy):
            if not callable(getattr(policy, "choose", None)):
                raise ValueError("allocation policy requires choose()")

    @property
    def policy_id(self):
        return self.mode

    def arbitrate(self, observation: Observation, belief: Belief,
                  candidates: tuple[ActionCandidate, ...],
                  available_leaders: tuple[str, ...],
                  previous_leader_id: str) -> ArbitrationResult:
        _policy_inputs(observation, belief)
        require_name(previous_leader_id, "previous leader")
        candidates = _candidate_tuple(candidates)
        available = tuple(available_leaders)
        if any(a not in (HUMAN, ROBOT) for a in available):
            raise ValueError("unknown available authority")
        require_unique(available, "available leaders")
        if not available:
            raise NoAvailableLeaderError("no leader available; decision must wait")

        common = RiskSensitivePolicy(
            alpha=self.alpha, risk_weight=self.risk_weight,
            duration_scale_s=self.duration_scale_s,
            failure_penalty_s=self.failure_penalty_s,
        ).choose(observation, belief, candidates, "common_objective")
        scores = {e.candidate.action_id: e for e in common.evaluations}
        proposals = []
        for leader, policy in ((HUMAN, self.human_policy), (ROBOT, self.robot_policy)):
            if leader not in available:
                proposals.append(AuthorityProposal(leader, False, None, None, None, None, 0., None, "leader_unavailable"))
                continue
            decision = _verify_policy_result(policy.choose(observation, belief, candidates, leader), candidates, leader, observation.tick)
            eval_ = scores.get(decision.selected_action_id)
            score = eval_.score if eval_ is not None else None
            transfer = self.switch_cost_s / self.duration_scale_s if previous_leader_id in (HUMAN, ROBOT) and leader != previous_leader_id else 0.
            adjusted = score + transfer if score is not None else None
            if adjusted is not None and not math.isfinite(adjusted):
                raise ValueError("authority score overflow")
            proposals.append(AuthorityProposal(
                leader, True, decision, eval_.expected_loss if eval_ else None,
                eval_.tail_loss if eval_ else None, score, transfer, adjusted,
                "scored_dispatch" if score is not None else "unscored_or_deferred",
            ))
        actual = [p for p in proposals if p.available]
        by_id = {p.leader_id: p for p in actual}
        incumbent = by_id.get(previous_leader_id)
        disagreement = len(actual) == 2 and actual[0].decision.selected_action_id != actual[1].decision.selected_action_id
        if self.mode.startswith("fixed_"):
            preferred = self.mode.removeprefix("fixed_")
            chosen = by_id.get(preferred) or incumbent or min(actual, key=lambda p: p.leader_id)
            reason = "fixed_preferred_available" if chosen.leader_id == preferred else "fixed_preferred_unavailable_fallback"
        elif len(actual) == 1:
            chosen = actual[0]
            reason = "only_available_leader"
        elif not disagreement:
            chosen = incumbent or min(actual, key=lambda p:p.leader_id)
            reason = "proposal_agreement_keep_incumbent" if incumbent else "proposal_agreement"
        else:
            scored = [p for p in actual if p.adjusted_score is not None]
            if scored:
                chosen = min(scored, key=lambda p:(p.adjusted_score, p.leader_id != previous_leader_id, p.leader_id))
                reason = "minimum_common_objective_with_transfer"
                if self.mode == "adaptive" and incumbent is not None and incumbent.adjusted_score is not None and chosen != incumbent:
                    threshold = self.hysteresis_s / self.duration_scale_s
                    if incumbent.adjusted_score - chosen.adjusted_score <= threshold + 1e-12:
                        chosen = incumbent
                        reason = "hysteresis_keep_incumbent"
            else:
                # No score means no defensible benefit from switching. Prefer a
                # declared incumbent, then a proposal with an action, then ID.
                chosen = incumbent or min(actual, key=lambda p:(p.decision.selected_action_id is None, p.leader_id))
                reason = "no_scored_proposal_keep_available_authority"
        selection = AuthoritySelection(observation.tick, self.policy_id, previous_leader_id,
                                       chosen.leader_id, reason)
        return ArbitrationResult(selection, chosen.decision, tuple(proposals), common.evaluations,
                                 disagreement, previous_leader_id in (HUMAN, ROBOT) and selection.leader_id != previous_leader_id)


def register_authority_policies(registry):
    """Registry factories for shared/adaptive arbiters; fixed v1 IDs preserved.

    The independent policies can also be injected programmatically by callers.
    Config factories expose the synthetic human preference and optional robot
    baseline mode; common objective parameters are independent of both.
    """
    from ..registry import ModelRegistration

    for mode in ("shared", "adaptive"):
        def factory(params, mode=mode):
            params = dict(params)
            human_preference = params.pop("human_self_preference_s", 1.0)
            robot_mode = params.pop("robot_mode", "risk_sensitive")
            if robot_mode == "risk_sensitive":
                robot = RiskSensitivePolicy()
            else:
                robot = BaselinePolicy(robot_mode)
            return AuthorityArbiter(mode=mode, human_policy=HumanProposalPolicy(human_preference),
                                    robot_policy=robot, **params)

        def validate(params, factory=factory):
            factory(params)

        registry.register(ModelRegistration("authority", mode, "1", factory, validate, output_units="dimensionless"))

