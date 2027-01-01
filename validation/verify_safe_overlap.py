"""Execute nominal A1 then stage-gated A2 while A1 retreats, one native clock."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import mujoco as mj
import numpy as np

from hrc_studio.human.execution import HumanTaskController
from hrc_studio.human.motion import HumanMotion
from hrc_studio.physics import MujocoBackend
from hrc_studio.robot.execution import robot_task_controller
from hrc_studio.robot.parking import is_robot_parked,RobotParkingController
from hrc_studio.robot.panda import PandaNativeModel
from hrc_studio.task.coordinator import TaskCoordinator,TaskStatus
from hrc_studio.task.graph import BASE,COVER_STAGE,assembly_graph
from hrc_studio.task.overlap import admit_a1_a2_tail,a1_tail_continuation
from hrc_studio.task.safety import SafetySupervisor
from hrc_studio.task.verification import verify_placements

ROOT=Path(__file__).resolve().parents[1]
ASSET=ROOT/'assets/workcells/assembly_human_v2.xml'


def run(seed=42, *, max_ticks=35000):
    sources=tuple(sorted((ROOT/"src/hrc_studio").rglob("*.py")))+(ASSET,ASSET.parent/"assembly_v2.xml",Path(__file__).resolve())
    fingerprint=lambda:{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    start_hashes=fingerprint()
    started=time.monotonic()
    b=MujocoBackend.from_xml_path(ASSET,reset_keyframe="panda_home")
    b.step(300)
    h=HumanMotion(b); safety=SafetySupervisor(b)
    arm=list(PandaNativeModel(b.model,prefix="panda_").arm_qpos_indices)
    ledger=TaskCoordinator(assembly_graph(),validated_capabilities=(("A1","human"),("A2","robot")))
    park=RobotParkingController(b,seed=seed)
    while not park.status.terminal:
        if park.prepare_tick():
            b.step();park.finish_tick()
        if b.tick>3000: raise RuntimeError("initial park timeout")
    if park.status.state!="completed": raise RuntimeError(str(park.status))
    initial_park=is_robot_parked(b)
    if not initial_park: raise RuntimeError("initial park proof missing")
    attempts={"human":ledger.dispatch("A1","human",b.snapshot(),held_parts=())}
    controllers={"human":HumanTaskController(b,"A1",h)}
    acknowledged=set(); finished=set(); stages={}; stage_events=[]; min_sep=.25; overlap=0; both_motion=0
    admission=None; shared_min=.25; shared_envelope_ticks=0; initial_tick=b.tick
    both_substantial_motion=0; max_shared_q_delta=0.;max_shared_wrist_delta=0.
    last_denial=None; denials=[]; min_overlap_wrist=None; first_overlap_tick=None; last_overlap_tick=None
    def held(): return tuple(sorted({p for c in controllers.values() for p in c.held_parts}))
    def measure(r):
        nonlocal min_sep
        if r.human_robot_distance_m is not None: min_sep=min(min_sep,r.human_robot_distance_m)
        if not r.permit_motion: raise RuntimeError("native supervisor stopped: "+r.reason)
    failure=None
    try:
        while b.tick<max_ticks:
            reading=safety.observe(); measure(reading)
            if "robot" not in controllers and "human" not in finished:
                a=admit_a1_a2_tail(b,layout=ASSET.name,human_controller=controllers["human"],safety_reading=reading,
                                   robot_idle=True,held_parts=held())
                if a.reason!=last_denial:
                    denials.append({"tick":b.tick,**asdict(a)});last_denial=a.reason
                if a.admitted:
                    admission={"tick":b.tick,"wrist":h.wrist.tolist(),**asdict(a)}
                    attempts["robot"]=ledger.dispatch("A2","robot",b.snapshot(),held_parts=held())
                    controllers["robot"]=robot_task_controller(b,"A2",seed=seed)
            if "robot" not in controllers and "human" in finished: raise RuntimeError("no overlap admission before A1 ended")
            q0=np.array(b.data.qpos[arm],copy=True); wrist0=h.wrist.copy(); before=b.tick
            prepared=[]; mocap=b.data.mocap_pos.copy(); quat=b.data.mocap_quat.copy()
            for agent,c in controllers.items():
                if agent in finished or agent in acknowledged: continue
                if agent=="human": h.set_speed_factor(reading.speed_limit_factor)
                else: c.set_speed_factor(reading.speed_limit_factor)
                for _ in range(8):
                    if c.status.terminal: break
                    if c.prepare_tick(): prepared.append(agent);break
                if stages.get(agent)!=c.status.stage:
                    stages[agent]=c.status.stage
                    stage_events.append({"tick":before,"agent":agent,"stage":c.status.stage})
            if b.tick!=before: raise RuntimeError("controller advanced clock")
            preflight=safety.observe(refresh_kinematics=True)
            if not preflight.permit_motion or (admission and "human" not in acknowledged and not a1_tail_continuation(b,human_controller=controllers["human"])):
                b.data.mocap_pos[:]=mocap;b.data.mocap_quat[:]=quat
                raise RuntimeError("overlap endpoint preflight refused")
            measure(preflight)
            shared=len(prepared)==2
            if shared:
                overlap+=1; shared_envelope_ticks+=1
                first_overlap_tick=before if first_overlap_tick is None else first_overlap_tick
                last_overlap_tick=before
                shared_min=min(shared_min,preflight.human_robot_distance_m)
            snapshot=b.step()
            if b.tick!=before+1: raise RuntimeError("shared clock step count mismatch")
            for agent in prepared: controllers[agent].finish_tick()
            after=safety.observe();measure(after)
            if shared:
                shared_min=min(shared_min,after.human_robot_distance_m)
                dq=float(np.linalg.norm(b.data.qpos[arm]-q0));dw=float(np.linalg.norm(h.wrist-wrist0))
                max_shared_q_delta=max(dq,max_shared_q_delta);max_shared_wrist_delta=max(dw,max_shared_wrist_delta)
                if dq>.00002 and dw>.0001: both_substantial_motion+=1
                if dq>1e-7 and dw>1e-7:
                    both_motion+=1
                    if min_overlap_wrist is None: min_overlap_wrist=h.wrist.tolist()
            for agent,c in controllers.items():
                if agent in finished: continue
                if c.status.terminal and agent not in acknowledged:
                    if c.status.state!="completed": raise RuntimeError(f"{agent} failed: {c.status}")
                    ledger.mark_execution_done(attempts[agent].id,snapshot);acknowledged.add(agent)
                if agent in acknowledged and ledger.sample(attempts[agent].id,snapshot,held_parts=held()).completed:
                    finished.add(agent)
            if len(finished)==2: break
        if not len(finished)==2: raise RuntimeError("episode limit")
    except RuntimeError as exc:
        failure=str(exc)
        for c in controllers.values():
            if not c.status.terminal:c.cancel()
        # Keep reservations for any unresolved physical outcomes.
    end_hashes=fingerprint()
    final=verify_placements((BASE,COVER_STAGE),b.snapshot(),held_parts=held())
    accepted=not failure and final.passed and not ledger.reservations and both_substantial_motion>0 and shared_envelope_ticks==overlap and min_sep>.10
    return {"protocol":"a1_release_park_tail_plus_a2","seed":seed,"layout":ASSET.name,"timestep_ns":b.dt_ns,
            "start_tick":initial_tick,"terminal_tick":b.tick,"failure":failure,"accepted":accepted,
            "admission":admission,"admission_transitions":denials,"overlap_ticks":overlap,"both_actual_motion_ticks":both_motion,
            "both_substantial_motion_ticks":both_substantial_motion,"substantial_motion_thresholds":{"robot_l2_joint_delta_rad":.00002,"human_wrist_delta_m":.0001},
            "max_shared_joint_delta_rad":max_shared_q_delta,"max_shared_wrist_delta_m":max_shared_wrist_delta,
            "first_overlap_tick":first_overlap_tick,"last_overlap_tick":last_overlap_tick,"first_both_motion_wrist":min_overlap_wrist,
            "minimum_clearance_m":min_sep,"minimum_overlap_clearance_m":shared_min,"overlap_envelope_ticks":shared_envelope_ticks,
            "stage_events":stage_events,"task_statuses":{k:v.value for k,v in ledger.statuses.items()},
            "safety_events":[asdict(e) for e in safety.events],"task_events":[asdict(e) for e in ledger.events],
            "reservations":dict(ledger.reservations),"final_predicates":asdict(final),"controller_statuses":{k:asdict(c.status) for k,c in controllers.items()},
            "runtime":{"mujoco":mj.__version__,"numpy":np.__version__,"wall_s":time.monotonic()-started},
            "source_sha256_start":start_hashes,"source_sha256_end":end_hashes,"source_changed_paths":[p for p in start_hashes if start_hashes[p]!=end_hashes[p]]}


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    result=run(args.seed);args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('accepted','failure','admission','terminal_tick','overlap_ticks','both_actual_motion_ticks','minimum_clearance_m','minimum_overlap_clearance_m','task_statuses','runtime')},indent=2))


