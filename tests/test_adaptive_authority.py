import math
from dataclasses import asdict
import pytest

from hrc_studio.core.contracts import (
    ActionCandidate, ActionEvaluation, Belief, Decision, Observation, PerformanceBelief,
)
from hrc_studio.decision.authority import (
    AuthorityArbiter, HumanProposalPolicy, register_authority_policies,
)
from hrc_studio.decision.baselines import BaselinePolicy, NoAvailableLeaderError
from hrc_studio.registry import ModelRegistry
from hrc_studio.config import ModelSpec


def fixture(human=8., robot=6., robot_failure=0., human_failure=0.):
    observation = Observation(20, 40_000_000)
    belief = Belief(20, "test_belief", (
        PerformanceBelief("human", "A2", human, 0., human_failure),
        PerformanceBelief("robot", "A2", robot, 0., robot_failure),
    ))
    candidates = (
        ActionCandidate("A2:human", "dispatch", "A2", "human"),
        ActionCandidate("A2:robot", "dispatch", "A2", "robot"),
        ActionCandidate("A3:robot", "dispatch", "A3", "robot", False, "blocked_fixture"),
        ActionCandidate("wait", "wait"),
    )
    return observation, belief, candidates


def arbiter(mode="adaptive", **kwargs):
    return AuthorityArbiter(mode=mode, human_policy=HumanProposalPolicy(4.),
                           robot_policy=BaselinePolicy("expected_loss"),
                           risk_weight=0., **kwargs)


@pytest.mark.parametrize("mode,expected", [("fixed_human","human"),("fixed_robot","robot")])
def test_fixed_modes_retain_requested_authority(mode, expected):
    obs, belief, candidates = fixture()
    outcome = arbiter(mode).arbitrate(obs,belief,candidates,("human","robot"),"human")
    assert outcome.selection.leader_id == outcome.decision.leader_id == expected
    assert outcome.decision.selected_action_id == f"A2:{expected}"
    assert outcome.disagreement
    assert len(outcome.proposals) == 2
    assert outcome.common_evaluations[2].candidate.rejection_reason == "blocked_fixture"


def test_adaptive_switch_when_improvement_exceeds_cost_and_hysteresis():
    obs, belief, candidates = fixture()
    result = arbiter(switch_cost_s=.5,hysteresis_s=.25).arbitrate(obs,belief,candidates,("robot","human"),"human")
    assert result.selection.leader_id == "robot"
    assert result.switched
    proposals = {p.leader_id:p for p in result.proposals}
    assert proposals["human"].common_score == 8.
    assert proposals["robot"].common_score == 6.
    assert proposals["robot"].adjusted_score == 6.5
    assert result.selection.reason == "minimum_common_objective_with_transfer"


def test_hysteresis_retains_incumbent_shared_switches():
    obs, belief, candidates = fixture(human=6.7,robot=6.)
    adaptive = arbiter(switch_cost_s=.5,hysteresis_s=.3).arbitrate(obs,belief,candidates,("human","robot"),"human")
    shared = arbiter("shared",switch_cost_s=.5,hysteresis_s=.3).arbitrate(obs,belief,candidates,("human","robot"),"human")
    assert adaptive.selection.leader_id == "human"
    assert adaptive.selection.reason == "hysteresis_keep_incumbent"
    assert shared.selection.leader_id == "robot"


def test_cost_by_itself_prevents_small_transfer():
    obs, belief, candidates = fixture(human=6.25,robot=6.)
    result = arbiter("shared",switch_cost_s=.5,hysteresis_s=0).arbitrate(obs,belief,candidates,("human","robot"),"human")
    assert result.selection.leader_id == "human"


def test_agreement_preserves_incumbent_independent_of_executor():
    obs, belief, candidates = fixture(human=8.,robot=2.)
    result = arbiter().arbitrate(obs,belief,candidates,("human","robot"),"human")
    assert not result.disagreement
    assert not result.switched
    assert result.selection.leader_id == "human"
    assert result.decision.selected_action_id == "A2:robot"


@pytest.mark.parametrize("mode", ["adaptive", "shared", "fixed_human", "fixed_robot"])
def test_unavailable_leader_fallback(mode):
    obs, belief, candidates = fixture()
    result = arbiter(mode).arbitrate(obs,belief,candidates,("robot",),"human")
    assert result.selection.leader_id == "robot"
    assert result.proposals[0].reason == "leader_unavailable"
    assert result.proposals[0].decision is None
    assert asdict(result)["selection"]["previous_leader_id"] == "human"


def test_no_available_requires_defer():
    obs,belief,candidates = fixture()
    with pytest.raises(NoAvailableLeaderError):
        arbiter().arbitrate(obs,belief,candidates,(),"human")


def test_no_scored_dispatch_preserves_incumbent():
    obs,belief,candidates = fixture()
    missing = Belief(20,"missing")
    result = arbiter().arbitrate(obs,missing,candidates,("human","robot"),"robot")
    assert result.decision.selected_action_id == "wait"
    assert result.selection.leader_id == "robot"
    assert all(p.common_score is None for p in result.proposals)


def test_mask_and_order_invariance():
    obs,belief,candidates=fixture()
    a=arbiter().arbitrate(obs,belief,candidates,("human","robot"),"robot")
    b=arbiter().arbitrate(obs,belief,tuple(reversed(candidates)),("robot","human"),"robot")
    assert a == b
    assert all(tuple(e.candidate for e in p.decision.evaluations) == tuple(sorted(candidates,key=lambda c:c.action_id)) for p in a.proposals)


def test_injected_policy_cannot_change_mask():
    obs,belief,candidates=fixture()
    class Bad:
        def choose(self,o,b,c,leader):
            changed=ActionCandidate("A3:robot","dispatch","A3","robot",True)
            return Decision(o.tick,"bad",leader,changed.action_id,(ActionEvaluation(changed),),"bad")
    with pytest.raises(ValueError,match="changed"):
        AuthorityArbiter(human_policy=Bad()).arbitrate(obs,belief,candidates,("human","robot"),"human")


def test_public_only_and_future_belief_rejection():
    obs,belief,candidates=fixture()
    with pytest.raises(ValueError,match="future"):
        arbiter().arbitrate(obs,Belief(21,"future"),candidates,("human","robot"),"human")
    with pytest.raises(ValueError,match="public"):
        arbiter().arbitrate(object(),belief,candidates,("human","robot"),"human")


def test_common_risk_objective_not_human_preferences():
    obs,belief,candidates=fixture(human=4.,robot=2.,robot_failure=.1)
    result=AuthorityArbiter(mode="shared",human_policy=HumanProposalPolicy(4.),
                           robot_policy=BaselinePolicy("expected_loss"),
                           switch_cost_s=0.,risk_weight=.5,alpha=.9).arbitrate(
                           obs,belief,candidates,("human","robot"),"robot")
    assert result.disagreement
    assert result.selection.leader_id=="human"
    human,robot=result.proposals
    assert math.isclose(human.common_score,4.)
    assert math.isclose(robot.common_score,7.5)
    assert math.isclose(robot.expected_loss,3.)
    assert math.isclose(robot.tail_loss,12.)


def test_registered_configurable_arbiter_and_validation():
    registry=ModelRegistry()
    register_authority_policies(registry)
    policy=registry.construct("authority",ModelSpec("adaptive","1",'{"human_self_preference_s":4,"robot_mode":"expected_loss","risk_weight":0,"switch_cost_s":0}'),available_observations=frozenset())
    obs,belief,candidates=fixture()
    assert policy.arbitrate(obs,belief,candidates,("human","robot"),"human").selection.leader_id=="robot"
    with pytest.raises(ValueError):
        AuthorityArbiter(hysteresis_s=-1.)

def test_initial_authority_is_not_a_handover():
    obs,belief,candidates=fixture()
    result=arbiter().arbitrate(obs,belief,candidates,("human","robot"),"unassigned")
    assert result.selection.leader_id=="robot"
    assert not result.switched
    assert all(p.switch_cost==0 for p in result.proposals)
