from pathlib import Path
import pytest
from hrc_studio.config import load_config, parse_config
from hrc_studio.collaboration import CollaborationSession
from hrc_studio.observation import OutcomeReport, OutcomeSensor, SensorConfig, PerformancePrior, BayesianPerformanceEstimator

BASE=Path(__file__).resolve().parents[1]/'configs/assembly_collaboration_ml_predictor.json'


def test_censored_failure_increases_risk_not_success_duration():
    p=PerformancePrior('robot','A2',18.)
    s=OutcomeSensor(('robot',),('A2',),dt_ns=2_000_000,seed=42,config=SensorConfig(delay_ticks=20))
    e=BayesianPerformanceEstimator([p],duration_mode='successful_only')
    initial=e.update(s.observe(0)).estimates[0]
    s.submit(OutcomeReport('robot','A2',1,100,1.262,False),now_tick=100)
    assert e.update(s.observe(119)).estimates[0]==initial
    failed=e.update(s.observe(120)).estimates[0]
    assert failed.duration_mean_s==initial.duration_mean_s and failed.duration_sd_s==initial.duration_sd_s
    assert failed.failure_probability==pytest.approx(2/11)
    s.submit(OutcomeReport('robot','A2',2,200,25.,True),now_tick=200)
    success=e.update(s.observe(220)).estimates[0]
    assert success.duration_mean_s>failed.duration_mean_s and success.failure_probability==pytest.approx(2/12)
    assert e.update(s.observe(221)).estimates[0]==success


def test_configured_predictor_cold_and_observed_adjustment():
    session=CollaborationSession(load_config(BASE));session._observe()
    assert session.predictor_evidence.successful_human_samples==0
    assert session.belief.model_id=='bayes-performance-success-v2'
    session.sensor.submit(OutcomeReport('human','A1',1,0,40.,True),now_tick=0)
    session._observe()
    assert session.predictor_evidence.applied and session.predictor_evidence.successful_human_samples==1
    assert session.belief.model_id=='bayes-performance-success-v2+ridge-proxy-v1'
    # Deliberately injected public report only tests integration; native
    # physical evidence is run separately by verify_ml_predictor.py.
    assert session.record()['collaboration']['predictor_evidence']['applied']
    session.reset();session._observe();assert not session.predictor_evidence.applied
    raw=load_config(BASE).to_dict();raw['models'].pop('predictor')
    no_ml=CollaborationSession(parse_config(raw));no_ml._observe()
    assert no_ml.belief.model_id=='bayes-performance-success-v2'
