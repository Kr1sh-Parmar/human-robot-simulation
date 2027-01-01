"""Simple, auditable allocation and authority baselines (Phase 6A).

Only immutable policy-visible data is accepted. Every policy receives the same
externally determined candidate mask. No baseline invokes physics, reads latent
worker state, or changes the safety constraints.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from ..core.contracts import (
    ActionCandidate, ActionEvaluation, AuthoritySelection, Belief, Decision,
    Observation, require_name, require_number, require_unique,
)
from ..core.rng import KeyedRNG

ALLOCATION_MODES = ("random_feasible", "human_first", "robot_first", "fastest", "expected_loss")
# Both verb forms are recognized, preserving explicit task/executor identities.
DISPATCH_KINDS = frozenset({"dispatch", "assign"})
HUMAN = "human"
ROBOT = "robot"


def _policy_inputs(observation: Observation, belief: Belief) -> None:
    if type(observation) is not Observation or type(belief) is not Belief:
        raise ValueError("policies require the public Observation and Belief contracts")
    if belief.tick > observation.tick:
        raise ValueError("future belief is unavailable to the policy")


def _dispatch(candidate: ActionCandidate) -> bool:
    return (candidate.kind in DISPATCH_KINDS and candidate.task_id is not None
            and candidate.executor_id is not None)


def _wait(candidate: ActionCandidate) -> bool:
    return candidate.kind == "wait" and candidate.task_id is None and candidate.executor_id is None


@dataclass(frozen=True, slots=True)
class BaselinePolicy:
    """Greedy single-dispatch comparator; no horizon or tail-risk calculation.

    For estimated actions, expected_loss is dimensionless:
        (mean duration [s] + failure_penalty_s * P(failure)) / duration_scale_s.
    Fastest minimizes mean duration / duration_scale_s. First-agent baselines
    prioritize eligible dispatches to their preferred executor then action ID;
    random is uniform over feasible dispatches. Wait is selected only if no
    scoreable/eligible dispatch exists; no synthetic candidate is fabricated.
    """
    mode: str
    run_seed: int = 0
    duration_scale_s: float = 1.0
    failure_penalty_s: float = 10.0

    def __post_init__(self):
        if self.mode not in ALLOCATION_MODES:
            raise ValueError(f"unsupported allocation baseline: {self.mode!r}")
        if type(self.run_seed) is not int:
            raise ValueError("run_seed must be an integer")
        for key in ("duration_scale_s", "failure_penalty_s"):
            require_number(getattr(self, key), key)
        if self.duration_scale_s <= 0 or self.failure_penalty_s < 0:
            raise ValueError("duration scale must be positive and failure penalty nonnegative")

    @property
    def policy_id(self) -> str:
        return self.mode

    def choose(self, observation: Observation, belief: Belief,
               candidates: tuple[ActionCandidate, ...], leader_id: str) -> Decision:
        _policy_inputs(observation, belief)
        require_name(leader_id, "leader_id")
        candidates = tuple(candidates)
        if any(type(candidate) is not ActionCandidate for candidate in candidates):
            raise ValueError("candidate input must contain ActionCandidate values")
        require_unique(tuple(c.action_id for c in candidates), "candidate IDs")

        estimates = {(item.agent_id, item.task_id): item for item in belief.estimates}
        evaluations: list[ActionEvaluation] = []
        feasible_dispatch: list[ActionEvaluation] = []
        waits: list[str] = []
        missing_estimates = 0
        preferred = HUMAN if self.mode == "human_first" else ROBOT
        for candidate in sorted(candidates, key=lambda item: item.action_id):
            if not candidate.feasible:
                # Preserve trusted rejection reason and never score an infeasible action.
                evaluations.append(ActionEvaluation(candidate))
                continue
            if _wait(candidate):
                waits.append(candidate.action_id)
                evaluations.append(ActionEvaluation(candidate))
                continue
            if not _dispatch(candidate):
                # Unsupported action kinds are logged, not chosen.
                evaluations.append(ActionEvaluation(candidate))
                continue
            estimate = estimates.get((candidate.executor_id, candidate.task_id))
            expected = None
            if estimate is not None:
                expected = ((estimate.duration_mean_s
                            + self.failure_penalty_s * estimate.failure_probability)
                            / self.duration_scale_s)
                if not math.isfinite(expected):
                    raise ValueError("expected loss overflow")
            score = None
            if self.mode in ("human_first", "robot_first"):
                score = 0.0 if candidate.executor_id == preferred else 1.0
            elif self.mode == "fastest" and estimate is not None:
                score = estimate.duration_mean_s / self.duration_scale_s
            elif self.mode == "expected_loss":
                score = expected
            evaluation = ActionEvaluation(candidate, expected_loss=expected, score=score)
            evaluations.append(evaluation)
            if self.mode == "random_feasible" or score is not None:
                feasible_dispatch.append(evaluation)
            else:
                missing_estimates += 1

        selection = None
        if feasible_dispatch:
            if self.mode == "random_feasible":
                # Candidate order and authority identity cannot perturb this draw.
                ids = tuple(item.candidate.action_id for item in feasible_dispatch)
                rng = KeyedRNG(self.run_seed).stream(
                    "allocation.baseline.random", observation.tick, observation.time_ns, *ids)
                selection = feasible_dispatch[rng.randrange(len(feasible_dispatch))].candidate.action_id
                reason = "uniform_feasible_dispatch"
            else:
                selected = min(feasible_dispatch, key=lambda item: (item.score, item.candidate.action_id))
                selection = selected.candidate.action_id
                reason = {
                    "human_first": "human_priority" if selected.candidate.executor_id == HUMAN else "human_unavailable_for_dispatch",
                    "robot_first": "robot_priority" if selected.candidate.executor_id == ROBOT else "robot_unavailable_for_dispatch",
                    "fastest": "minimum_estimated_duration",
                    "expected_loss": "minimum_expected_loss",
                }[self.mode]
                if missing_estimates:
                    reason += f";unscored_dispatches={missing_estimates}"
        else:
            selection = min(waits) if waits else None
            reason = ("no_scored_dispatch" if missing_estimates else "no_feasible_dispatch")
            reason += ";wait" if selection is not None else ";no_action"

        return Decision(observation.tick, self.policy_id, leader_id, selection,
                        tuple(evaluations), reason)


class NoAvailableLeaderError(ValueError):
    """No safe authority choice; caller must defer the decision."""


@dataclass(frozen=True, slots=True)
class FixedAuthorityPolicy:
    """Fixed human or robot authority, independent of the selected executor.

    If the configured authority is unavailable, preserve an available incumbent
    else choose the lexicographically first available authority. If nobody is
    available, stop with an explicit error instead of authorizing an absent
    leader. On the configured leader's return it resumes authority immediately.
    """
    preferred_leader_id: str

    def __post_init__(self):
        if self.preferred_leader_id not in (HUMAN, ROBOT):
            raise ValueError("fixed authority must prefer human or robot")

    @property
    def policy_id(self) -> str:
        return f"fixed_{self.preferred_leader_id}"

    def select(self, observation: Observation, belief: Belief,
               available_leaders: tuple[str, ...], previous_leader_id: str) -> AuthoritySelection:
        _policy_inputs(observation, belief)
        require_name(previous_leader_id, "previous_leader_id")
        leaders = tuple(available_leaders)
        for leader in leaders:
            require_name(leader, "available leader")
        require_unique(leaders, "available leader IDs")
        if not leaders:
            raise NoAvailableLeaderError("no leader available; decision must wait")
        if self.preferred_leader_id in leaders:
            leader = self.preferred_leader_id
            reason = "fixed_preferred_available"
        elif previous_leader_id in leaders:
            leader = previous_leader_id
            reason = "fixed_preferred_unavailable_keep_incumbent"
        else:
            leader = min(leaders)
            reason = "fixed_preferred_unavailable_fallback"
        return AuthoritySelection(observation.tick, self.policy_id, previous_leader_id, leader, reason)


def register_baselines(registry) -> None:
    """Install explicit, trusted v1 model registrations in a ModelRegistry."""
    from ..registry import ModelRegistration

    for mode in ALLOCATION_MODES:
        def factory(params, mode=mode):
            return BaselinePolicy(mode, **params)

        def validate(params, factory=factory):
            factory(params)

        registry.register(ModelRegistration(
            "allocation", mode, "1", factory, validate,
            output_units="dimensionless"))

    for leader in (HUMAN, ROBOT):
        def factory(params, leader=leader):
            if params:
                raise ValueError("fixed authority does not accept parameters")
            return FixedAuthorityPolicy(leader)

        def validate(params, factory=factory):
            factory(params)

        registry.register(ModelRegistration(
            "authority", f"fixed_{leader}", "1", factory, validate))
