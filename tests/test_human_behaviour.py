"""Actual public timestamp calibration and synthetic worker invariants."""
from dataclasses import replace
import json
import math
from pathlib import Path
import unittest

from hrc_studio.config import ModelSpec
from hrc_studio.core.contracts import LatentHumanState
from hrc_studio.core.rng import KeyedRNG
from hrc_studio.human.behaviour import (
    BehaviourParameters, EmpiricalTimingWorkerModel, HumanBehaviour,
    SyntheticWorkerModel, register_worker_models,
)
from hrc_studio.human.calibration import (
    DEFAULT_DATA, TimingFit, TimingRow, WORKERS, completed_history,
    evaluate_leave_one_worker_out, fit_timing_model, load_timing_rows,
)
from hrc_studio.registry import ModelRegistry


class TimingCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_timing_rows()

    def test_raw_counts_exclusions_and_hashes(self):
        self.assertEqual(len(self.data.rows), 903)
        self.assertEqual(len(self.data.exclusions), 3)
        self.assertEqual(sorted(x.raw_duration_s for x in self.data.exclusions), [-52, -4, -2])
        counts = [sum(x.worker == w for x in self.data.rows) for w in WORKERS]
        self.assertEqual(counts, [195, 286, 240, 182])
        manifest = json.loads((DEFAULT_DATA / "manifest.json").read_text(encoding="utf-8-sig"))
        expected = {f["path"]: f["sha256"] for f in manifest["files"] if f["path"].startswith("CW")}
        self.assertEqual(dict(self.data.file_hashes), expected)
        self.assertTrue(all(r.duration_s > 0 for r in self.data.rows))

    def test_worker_heldout_fit_no_leakage(self):
        train = ("CW1", "CW2", "CW3")
        fit = fit_timing_model(self.data.rows, train)
        poison = [replace(r, end_s=r.end_s + 400) if r.worker == "CW4" else r for r in self.data.rows]
        self.assertEqual(fit, fit_timing_model(poison, train))
        self.assertEqual(fit.count, 721)
        self.assertNotIn("CW4", fit.training_workers)
        self.assertEqual(TimingFit.from_dict(fit.as_dict()), fit)

    def test_chronological_visible_history_only(self):
        target = TimingRow("CW4", 10, 9, 1, 100, 110)
        completed = TimingRow("CW4", 2, 1, 1, 80, 90)
        overlapping = TimingRow("CW4", 3, 2, 1, 91, 101)
        old_session = TimingRow("CW4", 4, 3, 0, 70, 80)
        future_row = TimingRow("CW4", 11, 10, 1, 20, 40)
        other_worker = TimingRow("CW1", 2, 1, 1, 80, 90)
        boundary = TimingRow("CW4", 9, 8, 1, 95, 100)
        self.assertEqual(completed_history(
            [completed, overlapping, old_session, target, future_row, other_worker, boundary], target),
            (10., 5.))
        fit = fit_timing_model(self.data.rows, ("CW1", "CW2", "CW3"))
        prior = fit.predict()
        observed_long = fit.predict([30.0] * 20)
        self.assertGreater(observed_long.mean_s, prior.mean_s)
        with self.assertRaises(ValueError):
            fit.predict([0.0])
        with self.assertRaises(ValueError):
            fit.predict([float("nan")])

    def test_actual_eval_reports_each_worker_and_all_rows(self):
        result = evaluate_leave_one_worker_out(self.data)
        self.assertEqual(len(result["folds"]), 4)
        self.assertEqual(sum(f["causal"]["n"] for f in result["folds"]), 903)
        for f in result["folds"]:
            self.assertNotIn(f["held_out_worker"], f["fit"]["training_workers"])
            self.assertGreater(f["cold_rows"], 0)
            self.assertGreater(f["max_history_count"], 0)
            for name in ("baseline", "cold", "causal"):
                met = f[name]
                self.assertTrue(math.isfinite(met["rmse_s"]))
                self.assertLessEqual(met["mae_s"], met["rmse_s"] + 1e-10)
                self.assertTrue(0.0 <= met["coverage_90"] <= 1.)
                self.assertGreater(met["mean_interval_width_s"], 0.)


class HumanBehaviourTests(unittest.TestCase):
    def test_state_and_rest_work_bounds(self):
        model = SyntheticWorkerModel()
        self.assertIsInstance(model, HumanBehaviour)
        initial = model.initialize()
        work = model.advance(initial, 120, work_fraction=1, workload=.7, skill_gain=1)
        rest = model.advance(work, 120, work_fraction=0, workload=0)
        self.assertGreater(work.fatigue, initial.fatigue)
        self.assertGreater(work.skill, initial.skill)
        self.assertGreater(work.error_probability, initial.error_probability)
        self.assertLess(rest.fatigue, work.fatigue)
        self.assertEqual(rest.skill, work.skill)
        saturated = model.advance(work, 1e5, work_fraction=1, workload=1)
        self.assertLessEqual(saturated.fatigue, 1)
        self.assertGreaterEqual(saturated.error_probability, 0)
        self.assertLessEqual(saturated.error_probability, 1)
        self.assertEqual(initial, model.initialize())  # pure, no hidden mutation

    def test_exact_constant_load_timestep_invariance(self):
        model = SyntheticWorkerModel()
        initial = model.initialize()
        a = model.advance(initial, 50, work_fraction=.6, workload=.9)
        state = initial
        for _ in range(50):
            state = model.advance(state, 1, work_fraction=.6, workload=.9)
        self.assertAlmostEqual(a.fatigue, state.fatigue, places=13)
        self.assertAlmostEqual(a.error_probability, state.error_probability, places=13)

    def test_sample_order_independent_and_disturbance_separate(self):
        model = SyntheticWorkerModel()
        state = model.initialize("worker")
        rng = KeyedRNG(101)
        a = model.sample_attempt(state, "A1", 10, rng=rng, attempt=0)
        model.sample_attempt(state, "OTHER", 10, rng=rng, attempt=20)
        rng.stream("policy", 42).random()
        self.assertEqual(a, model.sample_attempt(state, "A1", 10, rng=rng, attempt=0))
        self.assertNotEqual(a.duration_s, model.sample_attempt(state, "A1", 10, rng=rng, attempt=1).duration_s)
        self.assertGreater(a.duration_mean_s, 10)
        self.assertGreater(a.duration_sd_s, 0)
        self.assertGreater(a.duration_s, 0)
        no_work = model.advance(state, 0, work_fraction=0, workload=0, available=False)
        with self.assertRaises(ValueError):
            model.sample_attempt(no_work, "A1", 10, rng=rng, attempt=0)
        with self.assertRaises(ValueError):
            model.advance(no_work, 5, work_fraction=1, workload=1)

    def test_configurable_extremes_and_validation(self):
        never_absent = SyntheticWorkerModel(BehaviourParameters(absence_probability=0))
        always_absent = SyntheticWorkerModel(BehaviourParameters(absence_probability=1))
        rng = KeyedRNG(0)
        self.assertTrue(never_absent.sample_availability(never_absent.initialize(), rng=rng, episode=0))
        self.assertFalse(always_absent.sample_availability(always_absent.initialize(), rng=rng, episode=0))
        deterministic = SyntheticWorkerModel(BehaviourParameters(
            initial_fatigue=0, initial_skill=1, duration_cv=0, base_error_probability=1))
        sample = deterministic.sample_attempt(deterministic.initialize(), "A1", 10, rng=rng, attempt=0)
        self.assertAlmostEqual(sample.duration_s, 10)
        self.assertEqual(sample.duration_sd_s, 0)
        self.assertTrue(sample.error)
        with self.assertRaises(ValueError):
            BehaviourParameters(initial_skill=1.1)
        with self.assertRaises(ValueError):
            BehaviourParameters(duration_cv=float("inf"))
        with self.assertRaises(ValueError):
            never_absent.advance(never_absent.initialize(), -1, work_fraction=0, workload=0)

    def test_empirical_worker_random_intercept_persists_across_tasks(self):
        fit = fit_timing_model(load_timing_rows().rows, ("CW1", "CW2", "CW3"))
        model = EmpiricalTimingWorkerModel(fit)
        state = model.initialize("agent")
        rng = KeyedRNG(51)
        mu, _ = model.log_duration_parameters(state, 10)
        effects = []
        for task in ("A1", "A2", "A3"):
            trial = model.sample_attempt(state, task, 10, rng=rng, attempt=0)
            residual = rng.stream("worker.duration", state.agent_id, task, 0).gauss(
                0., math.sqrt(fit.within_log_variance))
            effects.append(math.log(trial.duration_s) - mu - residual)
        for e in effects[1:]:
            self.assertAlmostEqual(e, effects[0], places=12)

    def test_model_registry_swap_and_serialized_fit(self):
        fit = fit_timing_model(load_timing_rows().rows, ("CW1", "CW2", "CW3"))
        registry = ModelRegistry()
        register_worker_models(registry)
        configs = (
            ModelSpec("synthetic_worker", "1", "{}"),
            ModelSpec("empirical_timing_worker", "1", json.dumps({"fit": fit.as_dict()})),
        )
        outcomes = []
        for spec in configs:
            model = registry.construct("human_behaviour", spec, available_observations=frozenset())
            state = model.initialize()
            trial = model.sample_attempt(state, "A1", 10, rng=KeyedRNG(42), attempt=0)
            outcomes.append(trial.duration_s)
            self.assertEqual(trial, model.sample_attempt(state, "A1", 10, rng=KeyedRNG(42), attempt=0))
        self.assertNotEqual(*outcomes)
        empirical = EmpiricalTimingWorkerModel(fit)
        self.assertEqual(empirical.fit, fit)


if __name__ == "__main__":
    unittest.main()
