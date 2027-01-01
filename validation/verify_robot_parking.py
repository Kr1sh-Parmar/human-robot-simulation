"""Reproduce the nominal A2 → park → A1 → A3 native clearance experiment.

This is a local physical controller test, not a full assembly session or a
policy experiment. The sample interval is explicit; it is not a certificate
of continuous separation. During parking its own live supervisor checks every
tick, independent of the reporting interval.
"""
from __future__ import annotations
from dataclasses import asdict
from argparse import ArgumentParser
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
import json
import numpy as np

from hrc_studio.human.motion import HumanMotion, human_workcell_backend
from hrc_studio.human.execution import HumanTaskController
from hrc_studio.robot.manipulation import PickPlaceController
from hrc_studio.robot.parking import RobotParkingController, is_robot_parked, PARK_Q
from hrc_studio.task.safety import SafetySupervisor
from hrc_studio.task.graph import assembly_graph
from hrc_studio.task.verification import verify_placements


def experiment(seed=42):
    b = human_workcell_backend()
    human = HumanMotion(b)
    safety = SafetySupervisor(b)
    graph = assembly_graph()
    records = []
    for _ in range(300):
        b.step()

    for stage in ("A2", "park", "A1", "A3"):
        if stage == "A2":
            c = PickPlaceController(b,seed=seed)
        elif stage == "park":
            assert not c.held_parts
            c = RobotParkingController(b,seed=seed)
        else:
            assert is_robot_parked(b)
            c = HumanTaskController(b, stage, human)
        start_tick = b.tick
        start = perf_counter()
        min_distance, max_drift = .25, 0.
        while not c.status.terminal:
            if c.prepare_tick():
                b.step()
                c.finish_tick()
            if b.tick % 10 == 0 or c.status.terminal:
                r = safety.observe()
                if r.human_robot_distance_m is None or not r.permit_motion:
                    c.cancel()
                    break
                min_distance = min(min_distance, r.human_robot_distance_m)
                if stage in ("A1", "A3"):
                    max_drift = max(max_drift, float(np.max(np.abs(b.data.qpos[:7]-PARK_Q))))
            if b.tick-start_tick > 20000:
                c.cancel()
                break
        verified = (is_robot_parked(b) if stage == "park" else
                    verify_placements(graph.by_id[stage].completion,b.snapshot(),held_parts=frozenset()).passed)
        records.append({"stage":stage,"status":asdict(c.status),"ticks":b.tick-start_tick,
                        "wall_s":perf_counter()-start,"sampled_clearance_lower_bound_m":min_distance,
                        "park_drift_rad":max_drift if stage in ("A1", "A3") else None,
                        "physical_predicate_passed":verified})
        print(stage,records[-1],flush=True)
        if c.status.state != "completed" or not verified:
            break
    return {"seed":seed,"physics_timestep_ns":b.dt_ns,"sample_interval_ticks":10,"mujoco_version":version("mujoco"),
            "records":records,"passed":len(records)==4 and all(r["physical_predicate_passed"] and
                r["status"]["state"] == "completed" for r in records)}


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    if args.out.exists():
        raise SystemExit("Refusing to replace existing evidence")
    result=experiment(args.seed)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    raise SystemExit(0 if result["passed"] else 1)
