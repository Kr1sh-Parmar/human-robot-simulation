"""Run actual MuJoCo servo and collision checks, saving numerical evidence."""
from dataclasses import asdict
from pathlib import Path
import json
import sys

import mujoco
import numpy as np

from hrc_studio.physics import MujocoBackend
from hrc_studio.robot.motion import JointPlanner, MotionController, MotionPlanningError

ROOT=Path(__file__).resolve().parents[1]
DETOUR=[-1.2926208576378904,1.6628,.846900793903477,-2.9718,
        1.8024760874598682,2.128746106815968,-.809834198984588]
BLOCKED=[.022363646622892475,1.0116092192398147,-.1746594405119084,
         -1.2090325179002146,-1.0747418543993141,3.224945111908501,2.710435760709408]


def load(name):
    return MujocoBackend.from_xml_path(ROOT/"assets/workcells"/name, reset_keyframe="panda_home")


def run_motion(name, goal=None):
    backend=load(name)
    planner=JointPlanner(backend)
    goal=planner.checker.current_q+np.array([.25,.15,.05,.10,.05,-.10,.10]) if goal is None else goal
    path=planner.plan(goal)
    controller=MotionController(backend,record_trace=True)
    controller.start(path)
    while controller.state=="running":
        controller.step()
    trace=controller.trace
    samples=[asdict(s) for s in trace if s.elapsed % 20 == 0 or s.elapsed in (1,len(trace))]
    if controller.status.state!="completed":
        raise RuntimeError(controller.status)
    return {"scene":name,"trajectory":asdict(path),"status":asdict(controller.status),
            "trace_interval_ticks":20,"trace_samples":samples}


def main():
    plain=JointPlanner(load("assembly_v1.xml"))
    obstructed=JointPlanner(load("assembly_obstacle_v1.xml"))
    assert not plain.check_configuration(BLOCKED)
    hits=obstructed.check_configuration(BLOCKED)
    assert hits
    try:
        obstructed.plan(BLOCKED)
    except MotionPlanningError as exc:
        rejected=str(exc)
    else:
        raise AssertionError("Blocked goal accepted")
    out={"python":sys.version,"mujoco":mujoco.__version__,"numpy":np.__version__,
         "direct":run_motion("assembly_v1.xml"),
         "detour":run_motion("assembly_obstacle_v1.xml",DETOUR),
         "obstacle":{"goal":BLOCKED,"hits":[asdict(hit) for hit in hits],"rejection":rejected}}
    dest=ROOT/"validation/results/robot_motion.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(dest)
    for label in ("direct","detour"):
        print(label,out[label]["status"],out[label]["trajectory"]["collision_samples"])


if __name__=="__main__":
    main()
