"""Reproducible nominal cover transfer trials.

Predeclare a 100-case design. Each trial starts with an independently selected
millimetre-scale source pose perturbation and IK seed. Pose initialization
occurs at tick zero before physical integration starts. All later motion and
object interaction are force/contact mediated. A partial prefix is explicitly
reported and cannot satisfy the 100-run release criterion.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
import hashlib
import platform
import math
import os
from pathlib import Path
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DESIGN_SEED=20261218


def design():
    rng=np.random.default_rng(DESIGN_SEED)
    return [{"trial":i,"ik_seed":int(rng.integers(0,2**31)),"source_dx_m":float(rng.uniform(-.002,.002)),
             "source_dy_m":float(rng.uniform(-.002,.002)),"source_yaw_rad":float(rng.uniform(-math.radians(1),math.radians(1)))}
            for i in range(100)]


def accepted(result):
    """Explicit R05 pose and settling checks in addition to controller state."""
    return (result.get("state")=="completed" and result.get("placement_error_m", math.inf)<=.010
            and result.get("placement_angle_rad",math.inf)<=math.radians(5)
            and result.get("stable_ticks",0)>=250 and result.get("max_lift_m",0.)>=.06)


def trial(case):
    import mujoco
    from hrc_studio.physics import MujocoBackend
    from hrc_studio.robot.manipulation import CoverTransfer
    t=time.perf_counter()
    backend=None
    ctl=None
    try:
        backend=MujocoBackend.from_xml_path(ROOT/"assets/workcells/assembly_v1.xml",reset_keyframe="panda_home")
        object_id=mujoco.mj_name2id(backend.model,mujoco.mjtObj.mjOBJ_BODY,"cover")
        joint=next(i for i in range(backend.model.njnt) if backend.model.jnt_bodyid[i]==object_id)
        addr=int(backend.model.jnt_qposadr[joint])
        q=backend.data.qpos
        # Change initial model state at tick zero; no pose rewrites after run starts.
        q[addr]+=case["source_dx_m"]
        q[addr+1]+=case["source_dy_m"]
        yaw=case["source_yaw_rad"]
        q[addr+3:addr+7]=[math.cos(yaw/2),0.,0.,math.sin(yaw/2)]
        mujoco.mj_forward(backend.model,backend.data)
        ctl=CoverTransfer(backend,seed=case["ik_seed"])
        result=asdict(ctl.run())
    except Exception as exc:
        result={"state":"exception","reason":repr(exc),"tick":backend.tick if backend is not None else 0}
    return {**case,"result":result,"acceptance_pass":accepted(result),
            "duration_wall_s":time.perf_counter()-t,
            "events":[asdict(e) for e in ctl.events] if ctl is not None else []}


def provenance():
    import mujoco
    import hrc_studio.robot.ik as ik
    import hrc_studio.robot.motion as motion
    import hrc_studio.robot.manipulation as manipulation
    import hrc_studio.physics as physics
    from pathlib import Path
    package_root=Path(manipulation.__file__).parents[1]
    digest=lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    files={str(path.relative_to(package_root)):digest(path) for path in sorted(package_root.rglob("*.py"))}
    return {"python":platform.python_version(),"mujoco":mujoco.__version__,"numpy":np.__version__,
            "source_root":str(package_root),"source_hashes":files,
            "scene_sha256":digest(ROOT/"assets/workcells/assembly_v1.xml")}


def write_report(output, cases, results, selected, t, prov, complete):
    result_list=sorted(results,key=lambda item:item["trial"])
    successes=sum(r["acceptance_pass"] for r in result_list)
    data={"schema_version":2,"design_seed":DESIGN_SEED,"planned_cases":cases,
          "selected_trials":[case["trial"] for case in selected],
          "attempted":len(result_list),"successes":successes,
          "release_100_trial_gate":complete and len(result_list)==100 and successes>=95
          and [r["trial"] for r in result_list]==list(range(100)),
          "run_complete":complete,"elapsed_wall_s":time.perf_counter()-t,
          "provenance":prov,"results":result_list}
    temp=output.with_suffix(output.suffix+".tmp")
    with temp.open("w",encoding="utf8") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp,output)
    return data


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--count",type=int,default=100)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if not 0<=args.start<100 or not 1<=args.count<=100-args.start or not 1<=args.workers<=16:
        p.error("valid range start/count within 0..99 and workers 1..16 required")
    cases=design()
    selected=cases[args.start:args.start+args.count]
    if args.output.exists() or args.output.with_suffix(args.output.suffix+".tmp").exists():
        p.error("Output must be new to preserve evidence")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
    results=[]
    t=time.perf_counter()
    prov=provenance()
    write_report(args.output,cases,results,selected,t,prov,False)
    def record(result):
        results.append(result)
        write_report(args.output,cases,results,selected,t,prov,False)
        print(result["trial"],result["result"]["state"],result["result"].get("reason"),flush=True)
    if args.workers==1:
        for r in map(trial,selected):
            record(r)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures={executor.submit(trial,case):case for case in selected}
            for future in as_completed(futures):
                try:
                    result=future.result()
                except Exception as exc:
                    result={**futures[future],"result":{"state":"exception","reason":repr(exc),"tick":0},
                            "acceptance_pass":False,"duration_wall_s":0.,"events":[]}
                record(result)
    data=write_report(args.output,cases,results,selected,t,prov,True)
    print(f"{data['successes']}/{len(results)} completed; 100-case gate = {data['release_100_trial_gate']}")


if __name__=="__main__":
    main()
