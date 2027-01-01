"""Two native MuJoCo fault injections exercising R06 without pose edits."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import argparse, json, time
import numpy as np
from verify_manipulation import provenance

ROOT=Path(__file__).resolve().parents[1]


def force_case(stage, force_n, duration_ticks, seed=11):
    from hrc_studio.physics import MujocoBackend
    from hrc_studio.robot.manipulation import CoverTransfer
    t=time.perf_counter()
    backend=MujocoBackend.from_xml_path(ROOT/"assets/workcells/assembly_v1.xml",reset_keyframe="panda_home")
    ctl=CoverTransfer(backend,seed=seed)
    activated=None
    samples=[]
    while not ctl.status.terminal:
        before=ctl.status
        if before.stage==stage and activated is None:
            activated=backend.tick
        active=activated is not None and backend.tick<activated+duration_ticks
        # Cartesian force at the cover center of mass, in world coordinates.
        # Changes affect integration only. No qpos/velocity/constraint rewrite.
        backend.data.xfrc_applied[ctl.object,:3]=force_n if active else (0.,0.,0.)
        if active and (backend.tick-activated)%25==0:
            samples.append({"tick":backend.tick,"position_m":backend.data.xpos[ctl.object].tolist(),
                            "left_normal_n":before.left_normal_n,"right_normal_n":before.right_normal_n})
        ctl.step()
    backend.data.xfrc_applied[ctl.object]=0.
    status=asdict(ctl.status)
    finite=bool(np.isfinite(backend.data.qpos).all() and np.isfinite(backend.data.qvel).all())
    return {"fault_stage":stage,"force_n":force_n,"duration_limit_ticks":duration_ticks,
            "injected_at_tick":activated,"state_finite":finite,
            "acceptance_pass":activated is not None and status["state"]=="failed" and finite,
            "controller_status":status,"event_trace":[asdict(e) for e in ctl.events],
            "samples":samples,"elapsed_wall_s":time.perf_counter()-t}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists(): p.error("output already exists")
    results=[]
    for stage, force, duration in (("transport",(8.,0.,-2.),150),("settle",(6.,0.,4.),150)):
        result=force_case(stage,force,duration)
        results.append(result)
        data={"schema_version":1,"provenance":provenance(),"results":results}
        temp=args.output.with_suffix(".tmp")
        temp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
        temp.replace(args.output)
        print(stage,result["acceptance_pass"],result["controller_status"]["reason"],flush=True)


if __name__=="__main__":
    main()
