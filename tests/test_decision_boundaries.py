"""Boundary/negative cases for public decision and trusted mask contracts."""
import pytest
from hrc_studio.core.contracts import ActionCandidate, ActionEvaluation, Belief, Decision, Observation, PerformanceBelief
from hrc_studio.decision.authority import AuthorityArbiter, HumanProposalPolicy, _verify_policy_result
from hrc_studio.decision.baselines import BaselinePolicy, FixedAuthorityPolicy, _dispatch, _wait
from hrc_studio.decision.lookahead import RetryLookaheadPolicy, retry_loss_distribution
from hrc_studio.decision.risk import RiskSensitivePolicy, WeightedLoss, duration_distribution, predictive_loss_distribution, weighted_upper_cvar

OBS=Observation(1,2_000_000)
BEL=Belief(1,'test',(PerformanceBelief('robot','A1',2.,0.,.1),))
DISPATCH=ActionCandidate('a','dispatch','A1','robot')
WAIT=ActionCandidate('wait','wait')

@pytest.mark.parametrize('make',[
    lambda:BaselinePolicy('unknown'),lambda:BaselinePolicy('fastest',run_seed=True),lambda:BaselinePolicy('fastest',failure_penalty_s=-1),lambda:BaselinePolicy('fastest',duration_scale_s=0),lambda:FixedAuthorityPolicy('invalid'),
    lambda:HumanProposalPolicy(failure_penalty_s=-1),lambda:HumanProposalPolicy(duration_scale_s=0),lambda:AuthorityArbiter(mode='invalid'),lambda:AuthorityArbiter(switch_cost_s=-1),lambda:AuthorityArbiter(duration_scale_s=0),lambda:AuthorityArbiter(failure_penalty_s=-1),lambda:AuthorityArbiter(alpha=1),lambda:AuthorityArbiter(alpha=-1),lambda:AuthorityArbiter(human_policy=object()),
    lambda:RiskSensitivePolicy(duration_scale_s=0),lambda:RiskSensitivePolicy(failure_penalty_s=-1),lambda:RiskSensitivePolicy(alpha=-1),lambda:RetryLookaheadPolicy(max_attempts=0),lambda:RetryLookaheadPolicy(max_attempts=True),lambda:RetryLookaheadPolicy(recovery_overhead_s=-1),
    lambda:weighted_upper_cvar((), .5),lambda:weighted_upper_cvar((object(),),.5),lambda:weighted_upper_cvar((WeightedLoss(1.,1.),),-1),lambda:duration_distribution(1.,-1),lambda:duration_distribution(1e-308,1e308),lambda:predictive_loss_distribution(object()),lambda:predictive_loss_distribution(BEL.estimates[0],duration_scale_s=0),lambda:predictive_loss_distribution(BEL.estimates[0],failure_penalty_s=-1),
    lambda:retry_loss_distribution(BEL.estimates[0],duration_scale_s=0),lambda:retry_loss_distribution(BEL.estimates[0],failure_penalty_s=-1),lambda:retry_loss_distribution(object()),lambda:retry_loss_distribution(BEL.estimates[0],object()),lambda:retry_loss_distribution(BEL.estimates[0],PerformanceBelief('robot','A2',2.,0.,0.))])
def test_invalid_policy_inputs(make):
    with pytest.raises(ValueError):make()

@pytest.mark.parametrize('policy',[BaselinePolicy('fastest'),RiskSensitivePolicy(),RetryLookaheadPolicy(),HumanProposalPolicy()])
def test_malformed_candidate_and_public_belief_rejected(policy):
    with pytest.raises(ValueError):policy.choose(OBS,BEL,(object(),),'robot')
    with pytest.raises(ValueError):policy.choose(OBS,object(),(DISPATCH,),'robot')

def test_unsupported_partial_action_and_unscored_wait():
    malformed=(ActionCandidate('d','dispatch','A1'),ActionCandidate('w','wait',executor_id='robot'),ActionCandidate('u','unknown'))
    assert not _dispatch(malformed[0]) and not _wait(malformed[1])
    for policy in (BaselinePolicy('fastest'),RiskSensitivePolicy(),RetryLookaheadPolicy(),HumanProposalPolicy()):
        decision=policy.choose(OBS,BEL,malformed,'robot')
        assert decision.selected_action_id is None and all(x.score is None for x in decision.evaluations)
    b=Belief(1,'invalid_moments',(PerformanceBelief('robot','A1',0.,1.,.1),))
    for policy in (RiskSensitivePolicy(),RetryLookaheadPolicy()):
        d=policy.choose(OBS,b,(DISPATCH,WAIT),'robot');assert d.selected_action_id=='wait' and 'invalid_estimates=1' in d.reason
    assert HumanProposalPolicy().choose(OBS,Belief(1,'empty'),(DISPATCH,WAIT),'human').selected_action_id=='wait'

def test_arbiter_rejects_unknown_authority_and_mismatched_context():
    with pytest.raises(ValueError,match='unknown available'):AuthorityArbiter().arbitrate(OBS,BEL,(DISPATCH,),('other',),'robot')
    candidate=(DISPATCH,)
    evaluation=(ActionEvaluation(DISPATCH),)
    for result in (object(),Decision(2,'bad','robot','a',evaluation,'bad'),Decision(1,'bad','human','a',evaluation,'bad')):
        with pytest.raises(ValueError,match='invalid decision context'):_verify_policy_result(result,candidate,'robot',1)
    unsupported=ActionCandidate('u','unknown')
    with pytest.raises(ValueError,match='unsupported'):_verify_policy_result(Decision(1,'bad','robot','u',(ActionEvaluation(unsupported),),'bad'),(unsupported,),'robot',1)

def test_authority_agreement_and_scored_unscored_disagreement():
    class Choose:
        def __init__(self,action):self.action=action
        def choose(self,o,b,c,leader):return Decision(o.tick,'probe',leader,self.action,tuple(ActionEvaluation(x) for x in c),'test')
    for mode in ('adaptive','shared'):
        arb=AuthorityArbiter(mode=mode,human_policy=Choose('wait'),robot_policy=Choose('a'))
        r=arb.arbitrate(OBS,BEL,(DISPATCH,WAIT),('human','robot'),'human')
        assert r.selection.leader_id=='robot' and r.disagreement
        r=arb.arbitrate(OBS,Belief(1,'empty'),(DISPATCH,WAIT),('human','robot'),'unassigned')
        assert r.selection.reason=='no_scored_proposal_keep_available_authority'
        agree=AuthorityArbiter(mode=mode,human_policy=Choose('a'),robot_policy=Choose('a'))
        assert agree.arbitrate(OBS,BEL,(DISPATCH,WAIT),('human','robot'),'unassigned').selection.reason=='proposal_agreement'
    assert AuthorityArbiter().arbitrate(OBS,BEL,(DISPATCH,WAIT),('robot',),'human').selection.reason=='only_available_leader'

def test_zero_mass_and_zero_failure_retry():
    assert weighted_upper_cvar((WeightedLoss(5.,1.),WeightedLoss(100.,0.)),.9)==pytest.approx(5.)
    b=PerformanceBelief('robot','A1',3.,0.,0.)
    law=retry_loss_distribution(b,b)
    assert len(law)==1 and law[0].loss==3.
