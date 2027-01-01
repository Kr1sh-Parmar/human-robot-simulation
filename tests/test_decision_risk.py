import math
import random

import pytest

from hrc_studio.config import ModelSpec
from hrc_studio.core.contracts import ActionCandidate, Belief, Observation, PerformanceBelief
from hrc_studio.decision.baselines import BaselinePolicy
from hrc_studio.decision.risk import (
    RiskSensitivePolicy, WeightedLoss, duration_distribution, predictive_loss_distribution,
    register_risk_policy, score_distribution, weighted_upper_cvar,
)
from hrc_studio.registry import ModelRegistry


def independent_equal_mass_cvar(losses, alpha):
    """Independent sorted equal-mass enumeration, fractional final sample."""
    ordered = sorted(losses, reverse=True)
    tail_count = len(ordered) * (1. - alpha)
    full = int(math.floor(tail_count))
    fraction = tail_count - full
    total = sum(ordered[:full])
    if fraction > 0. and full < len(ordered):
        total += fraction * ordered[full]
    return total / tail_count


@pytest.mark.parametrize("alpha", [0., .01, .15, .597, .6, .85, .9, .99, .999999])
def test_weighted_cvar_against_independent_expanded_enumerator(alpha):
    distribution = (WeightedLoss(-2., .2), WeightedLoss(10., .5), WeightedLoss(30., .3))
    expanded = [-2.] * 20 + [10.] * 50 + [30.] * 30
    expected = independent_equal_mass_cvar(expanded, alpha)
    assert weighted_upper_cvar(distribution, alpha) == pytest.approx(expected, abs=1e-9, rel=1e-12)
    assert weighted_upper_cvar(tuple(reversed(distribution)), alpha) == pytest.approx(expected, abs=1e-9)


def test_exact_example_fractional_boundary_and_blended_score():
    outcomes = (WeightedLoss(0., .2), WeightedLoss(10., .5), WeightedLoss(30., .3))
    result = score_distribution(outcomes, alpha=.6, risk_weight=.4)
    assert result.mean == pytest.approx(14.)
    # .3 mass at 30 and only .1 mass from the 10 atom.
    assert result.cvar == pytest.approx(25.)
    assert result.score == pytest.approx(.6 * 14. + .4 * 25.)


@pytest.mark.parametrize(("mean", "sd"), [(0., 0.), (3., 0.), (5., 2.), (3., 3.), (2., 5.), (.03, 1.4)])
def test_duration_moment_approximation_is_exact_and_nonnegative(mean, sd):
    distribution = duration_distribution(mean, sd)
    assert all(item.loss >= 0. and item.probability >= 0. for item in distribution)
    assert math.fsum(item.probability for item in distribution) == pytest.approx(1.)
    assert math.fsum(item.probability * item.loss for item in distribution) == pytest.approx(mean, abs=1e-9)
    variance = math.fsum(item.probability * (item.loss - mean)**2 for item in distribution)
    assert variance == pytest.approx(sd**2, abs=1e-9)


@pytest.mark.parametrize("failure_probability", [0., .2, 1.])
def test_joint_product_model_moments(failure_probability):
    belief = PerformanceBelief("human", "A1", 2., 5., failure_probability)
    loss = predictive_loss_distribution(belief, duration_scale_s=2., failure_penalty_s=10.)
    summary = score_distribution(loss)
    expected = (2. + 10. * failure_probability) / 2.
    expected_variance = (25. + 100. * failure_probability * (1. - failure_probability)) / 4.
    variance = math.fsum(item.probability * (item.loss - summary.mean)**2 for item in loss)
    assert summary.mean == pytest.approx(expected, abs=1e-9)
    assert variance == pytest.approx(expected_variance, abs=1e-9)
    assert sum(item.probability for item in loss) == pytest.approx(1.)


def test_predictive_distribution_matches_independent_cartesian_enumeration():
    # Here mean +/- SD gives durations 2 and 4. With Bernoulli failure of .2,
    # 10 equally-probable samples can be enumerated directly: each duration
    # occurs 5 times, of which 1 failure receives a penalty of 10.
    samples = [2.] * 4 + [12.] + [4.] * 4 + [14.]
    belief = PerformanceBelief("human", "A1", 3., 1., .2)
    law = predictive_loss_distribution(belief)
    for alpha in (.01, .75, .85, .95):
        summary = score_distribution(law, alpha, .6)
        mean = sum(samples) / len(samples)
        cvar = independent_equal_mass_cvar(samples, alpha)
        assert summary.mean == pytest.approx(mean, abs=1e-9)
        assert summary.cvar == pytest.approx(cvar, abs=1e-9)
        assert summary.score == pytest.approx(.4 * mean + .6 * cvar, abs=1e-9)


def test_alpha_and_bad_moments_rejected():
    with pytest.raises(ValueError):
        duration_distribution(0., 1.)
    with pytest.raises(ValueError):
        duration_distribution(-1., 1.)
    with pytest.raises(ValueError):
        weighted_upper_cvar((WeightedLoss(0., .9),), .5)
    with pytest.raises(ValueError):
        weighted_upper_cvar((WeightedLoss(0., 1.),), 1.)
    with pytest.raises(ValueError):
        score_distribution((WeightedLoss(10., 1.),), risk_weight=-1.)
    with pytest.raises(ValueError):
        WeightedLoss(float("nan"), 1.)
    with pytest.raises(ValueError):
        RiskSensitivePolicy(alpha=1.)


def fixtures():
    observation = Observation(13, 26_000_000)
    belief = Belief(13, "fixture_belief", (
        PerformanceBelief("human", "A1", 4., 0., 0.),
        PerformanceBelief("robot", "A1", 2., 0., .15),
        PerformanceBelief("robot", "A2", .01, 0., 0.),
    ))
    candidates = (
        ActionCandidate("A1:human", "assign", "A1", "human"),
        ActionCandidate("A1:robot", "assign", "A1", "robot"),
        ActionCandidate("A2:robot", "assign", "A2", "robot", False, "blocked approach"),
        ActionCandidate("wait", "wait"),
    )
    return observation, belief, candidates


def test_risk_vs_expected_preference_reversal_and_mask():
    observation, belief, candidates = fixtures()
    neutral = RiskSensitivePolicy(risk_weight=0.).choose(observation, belief, candidates, "human")
    baseline = BaselinePolicy("expected_loss").choose(observation, belief, candidates, "human")
    assert neutral.selected_action_id == baseline.selected_action_id == "A1:robot"
    risk = RiskSensitivePolicy(risk_weight=.5).choose(observation, belief, candidates, "human")
    assert risk.selected_action_id == "A1:human"
    evaluations = {e.candidate.action_id: e for e in risk.evaluations}
    assert evaluations["A1:robot"].expected_loss == pytest.approx(3.5)
    assert evaluations["A1:robot"].tail_loss == pytest.approx(12.)
    assert evaluations["A1:robot"].score == pytest.approx(7.75)
    assert evaluations["A1:human"].score == pytest.approx(4.)
    assert evaluations["A2:robot"].candidate.rejection_reason == "blocked approach"
    assert evaluations["A2:robot"].tail_loss is None
    assert evaluations["A2:robot"].score is None


def test_neutral_order_and_ties_with_finite_precision():
    observation, _, candidates = fixtures()
    equal = Belief(13, "equal", (
        PerformanceBelief("human", "A1", 4., 0., 0.),
        PerformanceBelief("robot", "A1", 3., 0., .1),
    ))
    policy = RiskSensitivePolicy(risk_weight=0.)
    a = policy.choose(observation, equal, candidates, "human")
    b = policy.choose(observation, equal, tuple(reversed(candidates)), "robot")
    assert a.selected_action_id == b.selected_action_id == "A1:human"
    assert a.evaluations == b.evaluations


def test_missing_invalid_forecasts_no_scoring_or_dispatch():
    observation, _, candidates = fixtures()
    invalid = Belief(13, "invalid", (PerformanceBelief("human", "A1", 0., 1., 0.),))
    decision = RiskSensitivePolicy().choose(observation, invalid, candidates, "human")
    assert decision.selected_action_id == "wait"
    assert "missing_estimates=1" in decision.reason and "invalid_estimates=1" in decision.reason
    assert all(e.score is None for e in decision.evaluations)
    without_wait = RiskSensitivePolicy().choose(observation, invalid, candidates[:-1], "human")
    assert without_wait.selected_action_id is None
    with pytest.raises(ValueError, match="future"):
        RiskSensitivePolicy().choose(observation, Belief(14, "future"), candidates, "human")


def test_registered_risk_plugin_can_be_configured():
    observation, belief, candidates = fixtures()
    registry = ModelRegistry()
    register_risk_policy(registry)
    policy = registry.construct("allocation", ModelSpec("risk_sensitive", "1", '{"risk_weight":0.9}'),
                                available_observations=frozenset())
    assert policy.choose(observation, belief, candidates, "robot").selected_action_id == "A1:human"


def test_multiple_independent_finite_distributions_with_fractional_mass():
    rng = random.Random(250)
    for _ in range(30):
        samples = [rng.randrange(-7, 30) / 3 for _ in range(50)]
        counts = {loss: samples.count(loss) for loss in set(samples)}
        distribution = tuple(WeightedLoss(loss, count / 50.) for loss, count in counts.items())
        alpha = rng.uniform(.05, .98)
        assert weighted_upper_cvar(distribution, alpha) == pytest.approx(
            independent_equal_mass_cvar(samples, alpha), abs=1e-9)
