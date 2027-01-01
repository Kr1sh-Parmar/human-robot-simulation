"""Native human assembly subset provenance, with independent clearance diagnostics.

This is an isolated, stationary-home-robot test. It records sampled geometric
clearance but does not implement the integrated supervisor's protective stop.
No component position assignment or task-graph success credit is performed.
"""
import argparse
import json
from pathlib import Path

from hrc_studio.human.motion import HumanMotion, human_workcell_backend
from hrc_studio.human.execution import HumanTaskController
from hrc_studio.task.verification import verify_placements
from hrc_studio.task.graph import assembly_graph
from hrc_studio.task.safety import SafetySupervisor


def run(tasks, sample_every=10):
    if sample_every < 1:
        raise ValueError("sample_every must be positive")
    backend=human_workcell_backend()
    motion=HumanMotion(backend)
    safety=SafetySupervisor(backend)
    rows=[]
    for task in tasks:
        ctrl=HumanTaskController(backend,task,motion)
        start=backend.tick
        minimum=1.
        while ctrl.prepare_tick():
            backend.step()
            ctrl.finish_tick()
            if backend.tick%sample_every==0:
                minimum=min(minimum,safety.observe().human_robot_distance_m)
        check=verify_placements(assembly_graph().by_id[task].completion,backend.snapshot(),held_parts=frozenset(motion.held_parts))
        row=dict(task=task,start_tick=start,end_tick=backend.tick,state=ctrl.status.state,
                 reason=ctrl.status.reason,wrist=motion.wrist.tolist(),elbow=motion.elbow.tolist(),
                 physical_check=check.passed,minimum_sampled_home_robot_clearance_m=minimum)
        rows.append(row)
        print(row,flush=True)
        if ctrl.status.state!='completed' or not check.passed:
            break
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order",choices=("left-first","right-first"),default="left-first")
    parser.add_argument("--sample-every",type=int,default=10)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    tasks=("A1","A3","A4") if args.order=="left-first" else ("A1","A4","A3")
    rows=run(tasks,args.sample_every)
    with args.output.open("x",encoding="utf8") as out:
        json.dump(rows,out,indent=2)
    raise SystemExit(0 if len(rows)==len(tasks) and all(r["physical_check"] and r["state"]=="completed" for r in rows) else 1)
