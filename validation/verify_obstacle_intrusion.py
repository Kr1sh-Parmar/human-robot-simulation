"""Run a native component-level intrusion trajectory and retain its evidence."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import sys

import mujoco
import numpy as np

from hrc_studio.physics import MujocoBackend
from hrc_studio.task.intrusion import START_M, ObstacleIntrusion
from hrc_studio.task.safety import SafetySupervisor

ROOT=Path(__file__).resolve().parents[1]
ASSET=ROOT/"assets/workcells/assembly_human_intrusion_v1.xml"


def report():
    start=perf_counter()
    b=MujocoBackend.from_xml_path(ASSET,reset_keyframe="panda_home")
    actor=ObstacleIntrusion(b)
    monitor=SafetySupervisor(b)
    b.step(300)
    previous=np.array(START_M)
    minimum_distance=.25
    max_speed=0.
    obstacle_contacts=0
    for _ in range(1230):
        sample=actor.prepare_tick()
        point=np.array(sample.position_m)
        max_speed=max(max_speed,float(np.linalg.norm(point-previous))/(b.dt_ns/1e9))
        previous=point
        reading=monitor.observe(refresh_kinematics=True)
        minimum_distance=min(minimum_distance,reading.obstacle_distance_m)
        snapshot=b.step()
        obstacle_contacts+=sum("intrusion_probe" in (c.body_a,c.body_b) for c in snapshot.contacts)
        reading=monitor.observe()
        minimum_distance=min(minimum_distance,reading.obstacle_distance_m)
    return {"scope":"native component; stationary agents, no task dispatched",
            "asset":str(ASSET.relative_to(ROOT)),"asset_sha256":sha256(ASSET.read_bytes()).hexdigest(),
            "mujoco_version":mujoco.__version__,"dt_ns":b.dt_ns,"final_tick":b.tick,
            "min_monitored_obstacle_distance_m":minimum_distance,"max_commanded_speed_mps":max_speed,
            "obstacle_contact_samples":obstacle_contacts,"motion_permitted_at_end":monitor.permit_motion,
            "stage_events":[asdict(e) for e in actor.events],"safety_events":[asdict(e) for e in monitor.events],
            "final_status":asdict(actor.status),"wall_seconds":perf_counter()-start}


if __name__=="__main__":
    if len(sys.argv)!=2:
        raise SystemExit("usage: verify_obstacle_intrusion.py NEW_OUTPUT.json")
    path=Path(sys.argv[1])
    if path.exists():
        raise SystemExit("output already exists; choose a new evidence path")
    result=report()
    with path.open("x",encoding="utf8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2,allow_nan=False))
