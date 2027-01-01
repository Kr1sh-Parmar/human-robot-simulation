import math
import unittest
from hrc_studio.core import Observation,ObservedFeature,LatentHumanState
from hrc_studio.observation import (OutcomeReport,OutcomeSensor,SensorConfig,
    PerformancePrior,BayesianPerformanceEstimator)


class TestCausalPerformance(unittest.TestCase):
    def test_delay_and_no_future_access(self):
        sensor = OutcomeSensor(("human",),("A1",),dt_ns=1000,seed=4,
                               config=SensorConfig(delay_ticks=10))
        prior = PerformancePrior("human","A1",10)
        estimator = BayesianPerformanceEstimator([prior])
        initial = estimator.update(sensor.observe(0)).estimates[0]
        sensor.submit(OutcomeReport("human","A1",1,100,20,False),now_tick=100)
        self.assertEqual(estimator.update(sensor.observe(109)).estimates[0],initial)
        result=estimator.update(sensor.observe(110)).estimates[0]
        self.assertGreater(result.duration_mean_s, initial.duration_mean_s)
        self.assertAlmostEqual(result.failure_probability,2/11)
        self.assertEqual(estimator.update(sensor.observe(150)).estimates[0],result)
        with self.assertRaises(ValueError): sensor.observe(109)

    def test_keyed_sensor_missingness(self):
        def sequence(order):
            s=OutcomeSensor(("human",),("A1","A2"),dt_ns=1000,seed=22,
                            config=SensorConfig(2,.3,.1))
            for task in order:
                s.submit(OutcomeReport("human",task,1,10,3,True),now_tick=10)
            return s.observe(12)
        self.assertEqual(sequence(("A1","A2")),sequence(("A2","A1")))
        sensor=OutcomeSensor(("human",),("A1",),dt_ns=1000,seed=1,
                             config=SensorConfig(missing_probability=1))
        sensor.submit(OutcomeReport("human","A1",1,2,3,True),now_tick=2)
        self.assertFalse(sensor.observe(100).features)

    def test_outcomes_only_from_completed_attempt(self):
        s=OutcomeSensor(("human",),("A1",),dt_ns=1000,seed=42)
        report=OutcomeReport("human","A1",1,10,10,True)
        with self.assertRaises(ValueError):
            s.submit(report,now_tick=9)
        with self.assertRaises(ValueError):
            s.submit(LatentHumanState("human",0,0,.5,True,.1),now_tick=10)
        s.submit(report,now_tick=10)
        with self.assertRaises(ValueError): s.submit(report,now_tick=10)

    def test_independent_priors_and_posterior_math(self):
        priors=[PerformancePrior("human","A1",10,.5,.5,1,3),PerformancePrior("robot","A1",8)]
        e=BayesianPerformanceEstimator(priors)
        p=e.update(Observation(0,0)).estimates
        s=OutcomeSensor(("human","robot"),("A1",),dt_ns=1,seed=8)
        s.submit(OutcomeReport("human","A1",1,1,40,True),now_tick=1)
        post=e.update(s.observe(1)).estimates
        self.assertAlmostEqual(post[0].duration_mean_s,20*math.exp((.25+.125)/2))
        self.assertAlmostEqual(post[0].failure_probability,1/5)
        self.assertEqual(p[1],post[1])

    def test_malformed_or_retroactive_bundle_rejected(self):
        e=BayesianPerformanceEstimator([PerformancePrior("human","A1",10)])
        def obs(t,d,include=True):
            fs=[ObservedFeature("outcome.human.A1.1.duration",d,1,"s")]
            if include: fs.append(ObservedFeature("outcome.human.A1.1.success",True,1))
            return Observation(t,t,features=tuple(fs))
        with self.assertRaises(ValueError): e.update(obs(1,5,False))
        good=e.update(obs(1,5))
        with self.assertRaises(ValueError): e.update(obs(2,7))
        self.assertEqual(e.update(obs(2,5)).estimates,good.estimates)

    def test_public_prior_transfer_without_heldout_leakage(self):
        from hrc_studio.human.calibration import load_timing_rows,fit_timing_model
        from hrc_studio.observation import prior_from_timing_fit
        data=load_timing_rows()
        workers=("CW1","CW2","CW3")
        fit=fit_timing_model(data.rows,workers)
        separate=fit_timing_model(tuple(x for x in data.rows if x.worker!="CW4"),workers)
        self.assertEqual(fit,separate)
        nominal=10
        prior=prior_from_timing_fit(fit,"human","A1",nominal)
        b=BayesianPerformanceEstimator([prior]).update(Observation(0,0)).estimates[0]
        predicted=fit.predict()
        self.assertAlmostEqual(b.duration_mean_s,predicted.mean_s*nominal/fit.training_median_s,places=6)
        self.assertEqual(b.failure_probability,.1)
