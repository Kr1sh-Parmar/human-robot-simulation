"""Independent branch-enumeration and public policy-mask checks."""
import itertools
import math

import pytest

from hrc_studio.config import ModelSpec
from hrc_studio.core.contracts import (ActionCandidate, Belief, Observation,
                                      PerformanceBelief, TaskObservation)
from hrc_studio.decision.lookahead import (RetryLookaheadPolicy, register_lookahead_policy,
                                          retry_loss_distribution)
from hrc_studio.decision.risk import RiskSensitivePolicy, score_distribution
from hrc_studio.registry import ModelRegistry


def _independent_reference(first_agent, backup_agent, alpha, weight):
    """Enumerate 32 equal-mass outcomes, including unused backup draws."""
    samples = []
    for t1, fail1, t2, fail2 in itertools.product([2., 6.], [0, 0, 0, 1], [2., 4.], [0, 1]):
        seconds = t1 + fail1 * (5. + 2. + (1. if first_agent != backup_agent else 0.) + t2 + 5. * fail2)
        samples.append(seconds / 2.)
    mean = sum(samples) / len(samples)
    tail_count = len(samples) * (1. - alpha)
    n_full = int(tail_count)
    descending = sorted(samples, reverse=True)
    total = sum(descending[:n_full])
    if n_full < len(samples):
        total += (tail_count - n_full) * descending[n_full]
    tail = total / tail_count
    return mean, tail, (1. - weight) * mean + weight * tail


@pytest.mark.parametrize("alpha", [0., .43, .75, .83, .91, .99])
@pytest.mark.parametrize("same_executor", [False, True])
def test_two_attempt_joint_loss_matches_independent_equal_mass_tree(alpha, same_executor):
    first = PerformanceBelief("robot", "A1", 4., 2., .25)
    backup = PerformanceBelief("robot" if same_executor else "human", "A1", 3., 1., .5)
    law = retry_loss_distribution(first, backup, duration_scale_s=2., failure_penalty_s=5.,
                                  recovery_overhead_s=2., reassign_overhead_s=1.)
    risk = score_distribution(law, alpha, .6)
    assert sum(atom.probability for atom in law) == pytest.approx(1.)
    assert (risk.mean, risk.cvar, risk.score) == pytest.approx(_independent_reference(
        first.agent_id, backup.agent_id, alpha, .6), abs=1e-11)


def _fixture(attempt=0, enable_observation=True, status="pending"):
    obs = Observation(13, 26_000_000, tasks=(TaskObservation("A1", status, attempt),) if enable_observation else ())
    belief = Belief(13, "fixture_belief", (
        PerformanceBelief("human", "A1", 4., 0., 0.),
        PerformanceBelief("robot", "A1", 2., 0., .15),
        PerformanceBelief("other", "A1", .01, 0., 0.),
        PerformanceBelief("robot", "A2", .02, 0., 0.),
    ))
    candidates = (
        ActionCandidate("A1:human", "assign", "A1", "human"),
        ActionCandidate("A1:robot", "dispatch", "A1", "robot"),
        ActionCandidate("A1:other", "assign", "A1", "other", False, "blocked approach"),
        ActionCandidate("A2:robot", "assign", "A2", "robot", False, "dependencies incomplete"),
        ActionCandidate("wait", "wait"),
        ActionCandidate("unknown", "unsupported"),
    )
    return obs, belief, candidates


def test_retry_lookahead_changes_one_step_ranking_and_reports_all_alternatives():
    obs, belief, candidates = _fixture()
    policy = RetryLookaheadPolicy(risk_weight=0.)
    assert RiskSensitivePolicy(risk_weight=0.).choose(obs, belief, candidates, "robot").selected_action_id == "A1:robot"
    decision = policy.choose(obs, belief, candidates, "robot")
    assert decision.selected_action_id == "A1:human"
    estimates = {x.candidate.action_id: x for x in decision.evaluations}
    assert estimates["A1:robot"].expected_loss == pytest.approx(4.025)
    assert estimates["A1:human"].expected_loss == 4.
    assert estimates["A1:other"].score is None
    assert estimates["A1:other"].candidate.rejection_reason == "blocked approach"
    assert estimates["A2:robot"].score is None
    assert estimates["wait"].score is None
    assert set(x.candidate for x in decision.evaluations) == set(candidates)
    assert "('A1:robot', 'A1:robot')" in decision.reason
    trace = policy.trace(obs, belief, candidates)
    assert {(p.action_id, p.backup_action_id) for p in trace.plans} == {
        ("A1:human", None), ("A1:robot", "A1:human"), ("A1:robot", "A1:robot")}
    assert next(x for x in trace.preferred if x.action_id == "A1:robot").unresolved_probability == pytest.approx(.0225)


@pytest.mark.parametrize(("attempt", "known", "status"), [(1, True, "pending"), (0, False, "pending"), (0, True, "running")])
def test_missing_context_or_last_attempt_exactly_reduces_to_one_step(attempt, known, status):
    obs, belief, candidates = _fixture(attempt, known, status)
    policy = RetryLookaheadPolicy(risk_weight=.4)
    decision = policy.choose(obs, belief, candidates, "robot")
    baseline = RiskSensitivePolicy(risk_weight=.4).choose(obs, belief, candidates, "robot")
    assert decision.selected_action_id == baseline.selected_action_id
    assert decision.evaluations == baseline.evaluations
    assert all(plan.backup_action_id is None for plan in policy.trace(obs, belief, candidates).plans)


def test_backup_cannot_cross_tasks_even_when_other_task_currently_admitted():
    obs, belief, candidates = _fixture()
    candidates = tuple(ActionCandidate(c.action_id, c.kind, c.task_id, c.executor_id)
                       if c.task_id == "A2" else c for c in candidates)
    plans = RetryLookaheadPolicy(risk_weight=0.).trace(obs, belief, candidates).plans
    assert all(plan.backup_action_id != "A2:robot" for plan in plans if plan.action_id == "A1:robot")


def test_optimizes_backup_under_whole_branch_risk_not_local_greedy():
    obs, belief, candidates = _fixture()
    # In the high-cost recovery branch, the reliable executor is cheaper than
    # repeating the uncertain robot under a tail-sensitive objective.
    policy = RetryLookaheadPolicy(alpha=.93, risk_weight=1.)
    trace = policy.trace(obs, belief, candidates)
    robot = next(p for p in trace.preferred if p.action_id == "A1:robot")
    assert robot.backup_action_id == "A1:human"
    assert robot.unresolved_probability == 0.
    all_robot_scores = [p.risk.score for p in trace.plans if p.action_id == "A1:robot"]
    assert robot.risk.score == min(all_robot_scores)


def test_determinism_across_candidate_order_and_stable_ties():
    obs, _, candidates = _fixture()
    belief = Belief(13, "equal", (PerformanceBelief("human", "A1", 2., 0., .25),
                                  PerformanceBelief("robot", "A1", 2., 0., .25)))
    policy = RetryLookaheadPolicy()
    a = policy.choose(obs, belief, candidates, "robot")
    b = policy.choose(obs, belief, tuple(reversed(candidates)), "robot")
    assert a == b and a.selected_action_id == "A1:human"
    assert all(plan.backup_action_id == "A1:human" for plan in policy.trace(obs, belief, candidates).preferred)


def test_missing_invalid_and_future_public_inputs_fail_closed():
    obs, _, candidates = _fixture()
    bad_belief = Belief(13, "bad", (PerformanceBelief("human", "A1", 0., 1., 0.),))
    policy = RetryLookaheadPolicy()
    decision = policy.choose(obs, bad_belief, candidates, "robot")
    assert decision.selected_action_id == "wait"
    assert all(x.score is None for x in decision.evaluations)
    assert "missing_estimates=1" in decision.reason and "invalid_estimates=1" in decision.reason
    with pytest.raises(ValueError, match="future"):
        policy.choose(obs, Belief(14, "future"), candidates, "robot")
    with pytest.raises(ValueError, match="duplicate"):
        policy.choose(obs, bad_belief, candidates + (candidates[0],), "robot")
    with pytest.raises(ValueError, match="same task"):
        retry_loss_distribution(PerformanceBelief("human", "A1", 1., 0., .2), PerformanceBelief("human", "A2", 1., 0., 0.))
    with pytest.raises(ValueError):
        RetryLookaheadPolicy(max_attempts=True)


def test_backup_overflow_is_not_silently_scored_as_one_attempt():
    obs = Observation(13, 26_000_000, tasks=(TaskObservation("A1", "pending"),))
    belief = Belief(13, "huge", (PerformanceBelief("human", "A1", 9e307, 0., 1.),))
    candidates = (ActionCandidate("A1:human", "assign", "A1", "human"), ActionCandidate("wait", "wait"))
    policy = RetryLookaheadPolicy(failure_penalty_s=0., recovery_overhead_s=9e307)
    decision = policy.choose(obs, belief, candidates, "robot")
    assert decision.selected_action_id == "wait"
    assert "invalid_backup_plans=1" in decision.reason
    assert all(e.score is None for e in decision.evaluations)


def test_registry_constructs_versioned_lookahead_plugin():
    obs, belief, candidates = _fixture()
    registry = ModelRegistry()
    register_lookahead_policy(registry)
    policy = registry.construct("allocation", ModelSpec("retry_lookahead", "1", '{"risk_weight":0}'),
                                available_observations=frozenset())
    assert policy.choose(obs, belief, candidates, "robot").selected_action_id == "A1:human"
