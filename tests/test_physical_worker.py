"""Trusted worker bridge: keyed private pace, authoritative clock, real physics."""
import math
import numpy as np
import pytest

from hrc_studio.core import AgentObservation
from hrc_studio.human.behaviour import BehaviourParameters, SyntheticWorkerModel, EmpiricalTimingWorkerModel
from hrc_studio.human.execution import HumanTaskController
from hrc_studio.human.motion import HumanMotion, human_workcell_backend
from hrc_studio.human.physical_behaviour import PhysicalWorkerRuntime
from hrc_studio.observation import OutcomeReport, OutcomeSensor, SensorConfig, PerformancePrior, BayesianPerformanceEstimator
from hrc_studio.task.graph import assembly_graph
from hrc_studio.task.verification import verify_placements

DT = 2_000_000


def _worker(fatigue=0., **changes):
    params = dict(initial_fatigue=fatigue, initial_skill=1., duration_cv=0.,
                  fatigue_duration_gain=2., novice_duration_gain=0., workload_duration_gain=0.,
                  base_error_probability=1.)
    params.update(changes)
    return SyntheticWorkerModel(BehaviourParameters(**params))


def test_worker_clock_and_safety_cap():
    worker = PhysicalWorkerRuntime(_worker(.5), seed=12, dt_ns=DT)
    worker.begin_attempt("A1", 1, 20., tick=0)
    assert worker.speed_factor(1.) == pytest.approx(.5)
    assert worker.speed_factor(.8) == pytest.approx(.5)
    assert worker.speed_factor(.1) == .1  # safety cap below worker lower bound wins
    assert worker.speed_factor(0.) == 0.
    for bad in (True, -1., 1.001, math.nan):
        with pytest.raises(ValueError): worker.speed_factor(bad)
    start = worker.state
    with pytest.raises(ValueError, match="exactly one"):
        worker.advance_tick(tick=2, working=True)
    assert worker.tick == 0 and worker.state == start
    worker.advance_tick(tick=1, working=True)
    assert worker.state.fatigue > start.fatigue
    assert worker.speed_factor(1.) == pytest.approx(.5)  # fixed sample for attempt
    previous = worker.state
    worker.advance_tick(tick=2, working=False)
    assert worker.state.fatigue < previous.fatigue
    with pytest.raises(ValueError, match="does not match"):
        worker.end_attempt("A1", 2, tick=2, success=True)
    worker.end_attempt("A1", 1, tick=2, success=False)
    trace = worker.private_records()[0]
    assert trace["working_ticks"] == 1 and trace["actual_elapsed_s"] == .004
    assert trace["private_sample"]["error"] and not trace["sampled_error_applied"]
    assert not trace["actual_success"]
    assert worker.speed_factor(1.) == 1.
    with pytest.raises(ValueError, match="duplicate"):
        worker.begin_attempt("A1", 1, 20., tick=2)
    trace["private_sample"]["duration_s"] = 0
    assert worker.private_records()[0]["private_sample"]["duration_s"] == pytest.approx(40.)


def test_unavailable_worker_and_causal_practice_credit():
    absent = PhysicalWorkerRuntime(_worker(absence_probability=1.), seed=9, dt_ns=DT)
    assert not absent.available and absent.speed_factor(1.) == 0.
    absent.advance_tick(tick=1, working=False)
    with pytest.raises(ValueError, match="unavailable"):
        absent.begin_attempt("A1", 1, 20., tick=1)
    with pytest.raises(ValueError, match="active attempt"):
        absent.advance_tick(tick=2, working=True)
    worker = PhysicalWorkerRuntime(_worker(initial_skill=.5, fatigue_duration_gain=0.), seed=9, dt_ns=DT)
    worker.begin_attempt("A1", 1, 20., tick=0)
    with pytest.raises(ValueError, match="actual elapsed"):
        worker.end_attempt("A1", 1, tick=0, success=True)
    worker.advance_tick(tick=1, working=True)
    worker.end_attempt("A1", 1, tick=1, success=False)
    assert worker.state.skill == .5
    worker.begin_attempt("A1", 2, 20., tick=1)
    worker.advance_tick(tick=2, working=True)
    worker.end_attempt("A1", 2, tick=2, success=True)
    assert worker.state.skill == pytest.approx(.54)


def test_swappable_empirical_model_replays_private_draw_and_keeps_outcomes_causal():
    from hrc_studio.human.calibration import load_timing_rows, fit_timing_model
    # Use the existing grouped public-data fit; no held-out worker in training.
    fit = fit_timing_model(load_timing_rows().rows, ("CW1", "CW2", "CW3"))
    model = EmpiricalTimingWorkerModel(fit)
    workers = [PhysicalWorkerRuntime(model, seed=32, dt_ns=DT) for _ in range(2)]
    for runtime in workers:
        runtime.begin_attempt("A1", 1, 20., tick=0)
        assert .25 <= runtime.speed_factor(1.) <= 1.
        assert runtime.private_records() == []  # no completed trace during attempt
        runtime.advance_tick(tick=1, working=True)
        runtime.end_attempt("A1", 1, tick=1, success=False)
    assert workers[0].private_records() == workers[1].private_records()
    sensor = OutcomeSensor(("human",), ("A1",), dt_ns=DT, seed=32, config=SensorConfig(delay_ticks=5))
    belief = BayesianPerformanceEstimator([PerformancePrior("human","A1",20.)])
    obs = sensor.observe(1,(AgentObservation("human",available=True,busy=False),))
    prior = belief.update(obs)
    assert not obs.features
    sensor.submit(OutcomeReport("human","A1",1,1,.002,False), now_tick=1)
    assert belief.update(sensor.observe(5)).estimates == prior.estimates
    delivered = sensor.observe(6)
    assert {x.name for x in delivered.features} == {"outcome.human.A1.1.duration", "outcome.human.A1.1.success"}
    assert belief.update(delivered).estimates != prior.estimates
    assert next(x.value for x in delivered.features if x.name.endswith(".duration")) == .002


def _execute_a1(fatigue):
    b = human_workcell_backend()
    h = HumanMotion(b)
    runtime = PhysicalWorkerRuntime(_worker(fatigue), dt_ns=b.dt_ns, seed=12)
    runtime.begin_attempt("A1",1,20.,tick=b.tick)
    controller = HumanTaskController(b,"A1",h)
    applied_factor = runtime.speed_factor(1.)
    peak = 0.
    while True:
        h.set_speed_factor(runtime.speed_factor(1.))
        before = b.tick
        old_elbow, old_wrist = h.elbow,h.wrist
        if not controller.prepare_tick(): break
        assert b.tick == before
        delta = max(np.linalg.norm(h.elbow-old_elbow),np.linalg.norm(h.wrist-old_wrist))
        peak = max(peak,delta)
        assert delta <= h.limits.max_point_speed_mps * h._update_ticks * DT / 1e9 * applied_factor + 1e-8
        b.step()
        assert b.tick == before+1
        controller.finish_tick()
        runtime.advance_tick(tick=b.tick, working=True)
        assert b.tick < 35_000
    assert controller.status.state == "completed",controller.status
    assert not controller.held_parts
    working_ticks = b.tick
    # Independent consecutive native physical placement checks after controller completes.
    for _ in range(250):
        b.step(); runtime.advance_tick(tick=b.tick, working=False)
        check = verify_placements(assembly_graph().by_id["A1"].completion,b.snapshot(),held_parts=frozenset())
        assert check.passed,check.reasons
    runtime.end_attempt("A1",1,tick=b.tick,success=True)
    assert runtime.tick == b.tick
    result = runtime.private_records()[0]
    assert result["working_ticks"] == working_ticks
    assert result["actual_success"] and result["private_sample"]["error"] and not result["sampled_error_applied"]
    assert result["actual_elapsed_s"] == pytest.approx(b.tick*DT/1e9)
    return result, peak


def test_native_a1_worker_pace_changes_real_execution_time_without_faking_completion():
    normal,p1 = _execute_a1(0.)
    slow,p2 = _execute_a1(.5)
    assert normal["worker_reference_factor"] == 1.
    assert slow["worker_reference_factor"] == pytest.approx(.5)
    assert slow["actual_elapsed_s"] > normal["actual_elapsed_s"]*1.4
    assert p2 <= p1*.51
    print(f"A1 native pace=1 / .5: {normal['actual_elapsed_s']:.3f} / {slow['actual_elapsed_s']:.3f} simulated s; max command update {p1:.6f} / {p2:.6f} m; 250 valid dwell ticks each")


