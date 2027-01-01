"""Causal model transfer tests using real sensor/Bayes/rational-policy interfaces."""
from dataclasses import replace
import json
from pathlib import Path
import pytest

from hrc_studio.config import ModelSpec, ConfigError
from hrc_studio.core import ActionCandidate, Observation, ObservedFeature
from hrc_studio.decision.risk import RiskSensitivePolicy
from hrc_studio.learning.timing_regression import RidgeTimingFit
from hrc_studio.learning.transfer import CausalTimingAdjustment, register_causal_timing_adjustment, OBSERVATION_REQUIREMENT
from hrc_studio.observation import OutcomeReport,OutcomeSensor,SensorConfig,PerformancePrior,BayesianPerformanceEstimator
from hrc_studio.registry import ModelRegistry

ARTIFACT = Path(__file__).resolve().parents[1]/"validation/results/timing_ridge_20261221/model.json"
NOMINAL = {("A1","human"):20.,("A3","human"):10.,("A3","robot"):11.}


@pytest.fixture(scope="module")
def predictor():
    return CausalTimingAdjustment(RidgeTimingFit.load(ARTIFACT))


def estimator():
    return BayesianPerformanceEstimator(PerformancePrior(a,t,s) for (t,a),s in NOMINAL.items())


def sensor(delay=0):
    return OutcomeSensor(("human","robot"),("A1","A3"),dt_ns=2_000_000,seed=42,
                         config=SensorConfig(delay_ticks=delay))


def test_no_history_failure_and_delivery_delay(predictor):
    s,est = sensor(2),estimator()
    obs=s.observe(0); base=est.update(obs)
    adjusted,evidence=predictor.adjust_with_evidence(obs,base,NOMINAL)
    assert adjusted is base and not evidence.applied and evidence.successful_human_samples==0
    s.submit(OutcomeReport("human","A1",1,1,500.,False),now_tick=1)
    obs=s.observe(3); base=est.update(obs)
    assert predictor.adjust(obs,base,NOMINAL) is base
    s.submit(OutcomeReport("human","A1",2,4,80.,True),now_tick=4)
    obs=s.observe(5); base=est.update(obs)
    assert predictor.adjust(obs,base,NOMINAL) is base  # successful report not yet delivered
    obs=s.observe(6); base=est.update(obs)
    adjusted,evidence=predictor.adjust_with_evidence(obs,base,NOMINAL)
    assert evidence.applied and evidence.successful_human_samples==1
    assert evidence.mean_factor>1 and evidence.sd_factor>1
    # The failed A1 attempt remains Bayesian evidence (unchanged by ML), but
    # does not enter learned history. No separate hidden information is needed.
    assert [b.failure_probability for b in adjusted.estimates]==[b.failure_probability for b in base.estimates]
    assert predictor.adjust(obs,base,NOMINAL)==adjusted
    with pytest.raises(ValueError, match="fresh Bayesian"):
        predictor.adjust(obs,adjusted,NOMINAL)


def test_bounded_moments_ignored_robot_and_unrelated_features(predictor):
    s,est = sensor(),estimator()
    s.submit(OutcomeReport("human","A1",1,10,10000.,True),now_tick=10)
    obs=s.observe(10); base=est.update(obs)
    bounded=replace(predictor,weight=1.,adjustment_min=.99,adjustment_max=1.01)
    adjusted,evidence=bounded.adjust_with_evidence(obs,base,NOMINAL)
    assert evidence.history_clipped_samples==1 and evidence.mean_factor==1.01 and evidence.sd_factor==1.01
    for prior,new in zip(base.estimates,adjusted.estimates,strict=True):
        assert (prior.agent_id,prior.task_id,prior.failure_probability)==(new.agent_id,new.task_id,new.failure_probability)
        if prior.agent_id=="human":
            assert new.duration_mean_s==pytest.approx(prior.duration_mean_s*1.01)
            assert new.duration_sd_s==pytest.approx(prior.duration_sd_s*1.01)
        else:
            assert prior is new
    # Unrelated channels and robot outcomes cannot be read as human ML timing.
    extended=replace(obs,features=obs.features+(ObservedFeature("outcome.robot.A3.1.duration",1.,10,"s"),
        ObservedFeature("outcome.robot.A3.1.success",True,10,"1"),ObservedFeature("unrelated",99.,10,"1")))
    assert bounded.adjust_with_evidence(extended,base,NOMINAL)==(adjusted,evidence)
    assert replace(bounded,weight=0).adjust(obs,base,NOMINAL) is base


def test_normalized_invariance_across_declared_nominals(predictor):
    def evidence(task,duration):
        s,est=sensor(),estimator()
        s.submit(OutcomeReport("human",task,1,10,duration,True),now_tick=10)
        obs=s.observe(10)
        return predictor.adjust_with_evidence(obs,est.update(obs),NOMINAL)[1]
    assert evidence("A1",30.)==evidence("A3",15.)  # both 1.5x relative time
    assert evidence("A1",30.)!=evidence("A1",10.)


def test_invalid_bundles_and_future_unavailable(predictor):
    s,est=sensor(),estimator(); obs=s.observe(10); baseline=est.update(obs)
    with pytest.raises(ValueError,match="future"):
        replace(obs,features=(ObservedFeature("outcome.human.A1.1.duration",20.,11,"s"),))
    duration=ObservedFeature("outcome.human.A1.1.duration",20.,10,"s")
    with pytest.raises(ValueError,match="incomplete"):
        predictor.adjust(replace(obs,features=(duration,)),baseline,NOMINAL)
    with pytest.raises(ValueError,match="invalid human outcome bundle"):
        predictor.adjust(replace(obs,features=(duration,ObservedFeature("outcome.human.A1.1.success",1,10,"1"))),baseline,NOMINAL)
    with pytest.raises(ValueError,match="same-tick"):
        predictor.adjust(obs,replace(baseline,tick=9),NOMINAL)
    with pytest.raises(ValueError,match="nominal duration"):
        predictor.adjust(obs,baseline,{})
    with pytest.raises(ValueError,match="adjustment range"):
        replace(predictor,adjustment_max=100.)


def test_registered_reload_and_risk_decision_respond_without_feasibility_change(predictor):
    registry=ModelRegistry(); register_causal_timing_adjustment(registry)
    spec=ModelSpec("causal_timing_adjustment","1",json.dumps({"artifact":predictor.fit.as_dict()}))
    with pytest.raises(ConfigError,match="unavailable observations"):
        registry.construct("predictor",spec,available_observations=frozenset())
    reloaded=registry.construct("predictor",spec,available_observations=frozenset({OBSERVATION_REQUIREMENT}))
    assert reloaded==predictor
    s,est=sensor(),estimator()
    s.submit(OutcomeReport("human","A1",1,10,80.,True),now_tick=10)
    obs=s.observe(10); base=est.update(obs)
    adjusted=predictor.adjust(obs,base,NOMINAL)
    assert reloaded.adjust(obs,base,NOMINAL)==adjusted
    candidates=(ActionCandidate("human_a3","dispatch","A3","human"),ActionCandidate("robot_a3","dispatch","A3","robot"),
                ActionCandidate("unsafe","dispatch","A1","human",False,"workspace-guard"))
    policy=RiskSensitivePolicy(risk_weight=0.)
    before=policy.choose(obs,base,candidates,"robot"); after=policy.choose(obs,adjusted,candidates,"robot")
    assert before.selected_action_id=="human_a3"
    assert after.selected_action_id=="robot_a3"
    for decision in (before,after):
        unsafe=next(e for e in decision.evaluations if e.candidate.action_id=="unsafe")
        assert unsafe.candidate.feasible is False and unsafe.score is None


def test_accepts_fresh_success_only_bayesian_v2_model_id(predictor):
    s,est=sensor(),estimator()
    s.submit(OutcomeReport("human","A1",1,10,80.,True),now_tick=10)
    obs=s.observe(10); base=replace(est.update(obs),model_id="bayes-performance-success-v2")
    adjusted=predictor.adjust(obs,base,NOMINAL)
    assert adjusted.model_id=="bayes-performance-success-v2+ridge-proxy-v1"
    with pytest.raises(ValueError,match="fresh Bayesian"):
        predictor.adjust(obs,adjusted,NOMINAL)
