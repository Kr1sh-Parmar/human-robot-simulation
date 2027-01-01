"""Partial closed-loop A2 demonstration on one authoritative MuJoCo engine.

Run .venv/Scripts/python.exe validation/partial_task_demo.py --output <new path>.
No human controller, task competition, concurrent work or full assembly is
claimed. Capability is explicitly limited to the verified nominal robot cover
transfer. Policy and estimator see only public observations and candidate
records. No body position or joint state is written by this orchestration.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

from hrc_studio.core.contracts import AgentObservation
from hrc_studio.decision.baselines import BaselinePolicy, FixedAuthorityPolicy
from hrc_studio.observation.performance import (
    BayesianPerformanceEstimator, OutcomeReport, OutcomeSensor, PerformancePrior, SensorConfig,
)
from hrc_studio.physics import MujocoBackend
from hrc_studio.robot.manipulation import PickPlaceController, PickPlaceSpec
from hrc_studio.task import TaskConflict, TaskCoordinator, TaskStatus, assembly_graph

ROOT=Path(__file__).resolve().parents[1]
SCENE=ROOT/"assets/workcells/assembly_v1.xml"


def run_demo(*,seed:int=11, forced_no_grasp:bool=False, delay_ticks:int=20):
    if not isinstance(seed,int) or isinstance(seed,bool):
        raise ValueError("integer seed required")
    clock_started=time.perf_counter()
    backend=MujocoBackend.from_xml_path(SCENE,reset_keyframe="panda_home")
    # Physical reset and ordinary settling only. No seeded task target poses.
    snapshot=backend.step(300)
    graph=assembly_graph()
    coordinator=TaskCoordinator(graph,validated_capabilities=(("A2","robot"),),timestep_ns=backend.dt_ns)
    sensor=OutcomeSensor(("human","robot"),graph.topological_ids,dt_ns=backend.dt_ns,seed=seed,
                         config=SensorConfig(delay_ticks=delay_ticks))
    # Declared synthetic prior for the demonstration, not empirical human data.
    prior=PerformancePrior("robot","A2",median_s=10.0,failure_alpha=1.,success_beta=9.)
    estimator=BayesianPerformanceEstimator((prior,))
    def observe(state):
        agents=(AgentObservation("human",available=False,busy=False),
                AgentObservation("robot",available=True,busy="robot" in coordinator.active_agents,
                                 active_task="A2" if "robot" in coordinator.active_agents else None))
        return sensor.observe(state.tick,agents,coordinator.observations())

    initial_obs=observe(snapshot)
    initial_belief=estimator.update(initial_obs)
    candidates=coordinator.candidates(snapshot,held_parts=(),available_agents=("robot",))
    authority=FixedAuthorityPolicy("robot").select(initial_obs,initial_belief,("robot",),"robot")
    policy=BaselinePolicy("expected_loss",run_seed=seed)
    decision=policy.choose(initial_obs,initial_belief,candidates,authority.leader_id)
    selected=next((c for c in candidates if c.action_id==decision.selected_action_id),None)
    if selected is None or selected.action_id!="A2:robot":
        raise RuntimeError("partial demo should only dispatch the validated A2 capability")
    attempt=coordinator.dispatch(selected.task_id,selected.executor_id,snapshot,
                                 held_parts=(),available_agents=("robot",))
    spec=PickPlaceSpec()
    if forced_no_grasp:
        spec=replace(spec,closing_command=255.)
    controller=PickPlaceController(backend,spec,seed=seed)
    max_calls=int(spec.max_seconds*1e9/backend.dt_ns)+200
    # Native manipulation controller owns every simulation tick until terminal.
    for _ in range(max_calls):
        status=controller.step()
        if status.terminal:
            break
    else:
        status=controller.cancel()
    snapshot=backend.snapshot()
    controller_completed=(status.state=="completed" and status.left_normal_n<.02 and status.right_normal_n<.02
                          and status.stable_ticks*backend.dt_ns>=500_000_000 and status.max_lift_m>=.06)
    check=None
    final_attempt=None
    if controller_completed:
        coordinator.mark_execution_done(attempt.id,snapshot)
        # Additional independent consecutive physical verification. The
        # controller's last hold/open command remains while the same native
        # engine takes ordinary physics steps. No state is overwritten.
        for _ in range(2*coordinator.verification_ns//backend.dt_ns+2):
            check=coordinator.sample(attempt.id,snapshot,held_parts=())
            if check.completed:
                final_attempt=check.attempt
                break
            if not check.checks.passed:
                break
            snapshot=backend.step()
        if final_attempt is None:
            coordinator.fail(attempt.id,snapshot,"independent final verification failed")
    else:
        coordinator.fail(attempt.id,snapshot,status.reason or "controller did not satisfy success checks")
    if final_attempt is None:
        # A failure is not an authorization to release locks. Recovery must
        # be confirmed by the actual controller and independent part rest.
        retreat_recovered=(status.state=="failed" and "open/retreat recovery completed" in status.reason
                           and status.left_normal_n<.02 and status.right_normal_n<.02)
        if retreat_recovered:
            try:
                final_attempt=coordinator.confirm_safe_release(attempt.id,snapshot,held_parts=(),controllers_safe=True)
            except TaskConflict:
                pass
    submitted=False
    immediate_observation=None
    delayed_observation=None
    immediate_belief=None
    delayed_belief=None
    if final_attempt is not None:
        success=final_attempt.status is TaskStatus.SUCCEEDED
        terminal_tick=final_attempt.ended_tick
        duration_s=(terminal_tick-attempt.started_tick)*backend.dt_ns/1e9
        report=OutcomeReport("robot","A2",attempt.number,terminal_tick,duration_s,success)
        sensor.submit(report,now_tick=terminal_tick)
        submitted=True
        immediate_observation=observe(snapshot)
        immediate_belief=estimator.update(immediate_observation)
        for _ in range(delay_ticks):
            snapshot=backend.step()
        delayed_observation=observe(snapshot)
        delayed_belief=estimator.update(delayed_observation)
    latest=next(item for item in coordinator.attempts if item.id==attempt.id)
    return {
        "experiment":"partial_a2_robot_only_v1",
        "scope":"single verified capability; not comparative full assembly",
        "scene":str(SCENE.relative_to(ROOT)),
        "seed":seed,"forced_no_grasp":forced_no_grasp,"delay_ticks":delay_ticks,
        "dt_ns":backend.dt_ns,"synthetic_prior":asdict(prior),
        "initial_observation":asdict(initial_obs),"initial_belief":asdict(initial_belief),
        "authority":asdict(authority),"decision":asdict(decision),
        "controller_status":asdict(status),"controller_events":[asdict(event) for event in controller.events],
        "verification":asdict(check) if check is not None else None,
        "attempt":asdict(latest),"task_statuses":{k:v.value for k,v in coordinator.statuses.items()},
        "reservations":dict(coordinator.reservations),
        "task_events":[asdict(event) for event in coordinator.events],
        "outcome_submitted":submitted,
        "immediate_observation":asdict(immediate_observation) if immediate_observation else None,
        "immediate_belief":asdict(immediate_belief) if immediate_belief else None,
        "delayed_observation":asdict(delayed_observation) if delayed_observation else None,
        "delayed_belief":asdict(delayed_belief) if delayed_belief else None,
        "assembly_complete":coordinator.complete,
        "final_tick":backend.tick,
        "wall_seconds":time.perf_counter()-clock_started,
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=11)
    parser.add_argument("--forced-no-grasp",action="store_true")
    parser.add_argument("--delay-ticks",type=int,default=20)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        parser.error("output already exists (preserve previous trial)")
    result=run_demo(seed=args.seed,forced_no_grasp=args.forced_no_grasp,delay_ticks=args.delay_ticks)
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps({"attempt":result["attempt"],"controller_status":result["controller_status"],
                      "outcome_submitted":result["outcome_submitted"],"assembly_complete":result["assembly_complete"],
                      "wall_seconds":result["wall_seconds"],"output":str(args.output)},indent=2))
    return 0 if result["attempt"]["status"]=="succeeded" else 2


if __name__=="__main__":
    raise SystemExit(main())
