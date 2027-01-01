"""Audit existing native robot task trajectories without changing production controllers.

R02/R03/R04 validation only. All motion uses the existing physics/servo engine;
initial pre-seated prerequisites are explicitly labelled. Instrumentation reads
accepted plans and native measured states, never changes planner decisions.
"""
from __future__ import annotations
from dataclasses import asdict,replace
from pathlib import Path
from hashlib import sha256
import argparse,json,math,platform,time
import numpy as np
import mujoco
from hrc_studio.physics import MujocoBackend
from hrc_studio.robot.manipulation import PickPlaceController, robot_task_spec, _angle
from hrc_studio.robot.execution import robot_task_controller
from hrc_studio.robot.motion import MotionController,JointPlanner,MotionPlanningError,LOW,HIGH,VEL,ACC
from hrc_studio.robot.ik import solve_ik
from hrc_studio.task.graph import (assembly_graph,TaskGraph,BASE,BASE_PARTS,COVER_STAGE,I1_STAGE,I2_STAGE,FULL_ASSEMBLY)
from hrc_studio.task.coordinator import TaskCoordinator
from hrc_studio.task.verification import verify_placements
from hrc_studio.task.safety import SafetySupervisor

ROOT=Path(__file__).resolve().parents[1]
STAGES=("approach","descend","lift","transport","lower","retreat")
SEEDS={"stage":42,"blocks":11,"final":11,"adverse":13}
SCENE="assembly_human_v1.xml"

def hashes():
    paths=[p for folder in ("src/hrc_studio/robot","src/hrc_studio/physics","src/hrc_studio/core","src/hrc_studio/task","assets")
           for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc']
    paths.append(Path(__file__))
    return {str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}

def backend(scene=SCENE):
    return MujocoBackend.from_xml_path(ROOT/"assets/workcells"/scene,reset_keyframe="panda_home")

def verify(b,predicates):
    checked=verify_placements(tuple(predicates),b.snapshot(),held_parts=())
    if not checked.passed:
        raise RuntimeError(f"Fixture or terminal predicate rejected: {checked.reasons}")

def fixture(b,predicates):
    for t in predicates:
        ref=b.data.xpos[b.model.body(t.reference).id].copy()
        a=b.model.jnt_qposadr[b.model.joint(t.part+'_free').id]
        b.data.qpos[a:a+7]=np.r_[ref+np.asarray(t.offset_m),t.rotation_wxyz]
        mujoco.mj_forward(b.model,b.data)
    b.step(300); verify(b,predicates)

class Audit:
    """Read-only interception of actual accepted trajectories and measured ticks."""
    def __init__(self):
        self.records=[]; self.holds=[]; self.motions={}; self.failures=[]; self.task=""; self.originals={}
    def __enter__(self):
        orig_plan=PickPlaceController._plan; orig_finish=MotionController.finish_tick
        orig_hold=PickPlaceController._advance_stage
        self.originals={"plan":orig_plan,"finish":orig_finish,"hold":orig_hold}
        audit=self
        def plan(c):
            target=c._motion_destination().copy(); rotation=c.rotation.copy()
            called_tick=c.backend.tick
            try: orig_plan(c)
            except Exception as e:
                audit.failures.append({"task":audit.task,"object":c.spec.object_name,"stage":c._stage,"tick":called_tick,"reason":str(e)})
                raise
            motion=c._motion; tr=motion.trajectory
            fk=c.base@c.robot.native_forward_kinematics(tr.goal)["tcp"]
            maxvel=np.zeros(7); maxacc=np.zeros(7)
            for a,b,ticks in zip(tr.waypoints[:-1],tr.waypoints[1:],tr.segment_ticks,strict=True):
                displacement=np.abs(np.asarray(b)-a); seconds=ticks*tr.dt_ns/1e9
                maxvel=np.maximum(maxvel,1.875*displacement/seconds)
                maxacc=np.maximum(maxacc,(10/math.sqrt(3))*displacement/seconds**2)
            record={"task":audit.task,"object":c.spec.object_name,"destination_site":c.spec.destination_site,"stage":c._stage,"start_tick":called_tick,
                    "target_tcp_m":target.tolist(),"target_rotation":rotation.tolist(),"planned_tcp_m":fk[:3,3].tolist(),
                    "planned_fk_position_error_m":float(np.linalg.norm(fk[:3,3]-target)),
                    "planned_fk_orientation_error_deg":math.degrees(_angle(fk[:3,:3],rotation)),
                    "trajectory":asdict(tr),"contact_exemptions":sorted(sorted(x) for x in motion.checker.allowed_contacts),
                    "forbidden_penetration_tolerance_m":motion.checker.penetration_tolerance_m,
                    "planned_max_velocity_rad_s_by_joint":maxvel.tolist(),"planned_max_acceleration_rad_s2_by_joint":maxacc.tolist(),
                    "actual_limit_excess_rad":0.,"actual_max_velocity_rad_s_by_joint":[0.]*7,"actual_sum_squared_error":0.,"actual_joint_samples":0,
                    "samples":[],"end":None}
            audit.records.append(record); audit.motions[id(motion)]=(record,c, target,rotation)
        def finish(m):
            entry=audit.motions.get(id(m))
            if entry is None: return orig_finish(m)
            record,c,target,rotation=entry
            status=orig_finish(m)
            q=m.checker.current_q; v=m.backend.data.qvel[m.d_indices].copy()
            target_q,target_vel,_=m.trajectory.sample_progress(m.trajectory_tick)
            error=q-target_q
            record["actual_limit_excess_rad"]=max(record["actual_limit_excess_rad"],float(np.max(np.maximum(np.maximum(LOW-q,q-HIGH),0.))))
            record["actual_max_velocity_rad_s_by_joint"]=np.maximum(record["actual_max_velocity_rad_s_by_joint"],np.abs(v)).tolist()
            record["actual_sum_squared_error"]+=float(error@error);record["actual_joint_samples"]+=7
            if m.elapsed%25==0 or m.elapsed==1 or status.state!="running":
                record["samples"].append({"tick":m.backend.tick,"trajectory_tick":m.trajectory_tick,"reference_q":target_q.tolist(),"reference_qdot":(target_vel*m.speed_factor).tolist(),"actual_q":q.tolist(),"actual_qdot":v.tolist()})
            if status.state!="running":
                tcp=c._tcp(); orientation=c.data.xmat[c.robot.hand_body_id].reshape(3,3).copy()
                record["end"]={"status":asdict(status),"actual_tcp_m":tcp.tolist(),"actual_orientation":orientation.tolist(),
                    "actual_position_error_m":float(np.linalg.norm(tcp-target)),"actual_orientation_error_deg":math.degrees(_angle(orientation,rotation)),
                    "independent_rms_rad":math.sqrt(record["actual_sum_squared_error"]/record["actual_joint_samples"]),
                    "endpoint_joint_max_error_rad":float(np.max(np.abs(q-np.asarray(m.trajectory.goal)))),
                    "live_forbidden_hits": [asdict(x) for x in m.checker.check_live()]}
                del audit.motions[id(m)]
            return status
        def hold(c,name,reason=""):
            if c._stage in ("close","open"):
                audit.holds.append({"task":audit.task,"object":c.spec.object_name,"stage":c._stage,"tick":c.backend.tick,
                    "transition":name,"reason":reason,"finger_forces_n":list(c._contact_forces()[:2]),"actual_tcp_m":c._tcp().tolist()})
            return orig_hold(c,name,reason)
        PickPlaceController._plan=plan;MotionController.finish_tick=finish;PickPlaceController._advance_stage=hold
        return self
    def __exit__(self,*exc):
        PickPlaceController._plan=self.originals["plan"];MotionController.finish_tick=self.originals["finish"];PickPlaceController._advance_stage=self.originals["hold"]

def drive(b,c,safety,ledger=None,attempt=None,max_loops=45000):
    min_sep=.25; first_ack=None; ack=None
    for _ in range(max_loops):
        if c.status.terminal: break
        reading=safety.observe(); min_sep=min(min_sep,reading.human_robot_distance_m)
        if not reading.permit_motion: raise RuntimeError(f"Safety stop {reading}")
        c.set_speed_factor(reading.speed_limit_factor)
        if c.prepare_tick():
            b.step();c.finish_tick()
            if ledger is not None and c.awaiting_intermediate:
                s=b.snapshot();result=ledger.sample_intermediate(attempt.id,s,held_parts=c.held_parts)
                first_ack=first_ack if first_ack is not None else b.tick
                if result.completed:
                    c.acknowledge_intermediate(result,snapshot=s);ack=b.tick
    if c.status.state!="completed" or c.held_parts:
        raise RuntimeError(f"Task execution did not complete: {c.status}; held={c.held_parts}")
    return {"status":asdict(c.status),"minimum_human_robot_distance_m_capped":min_sep,"events":[asdict(e) for e in c.events],"ack_first_tick":first_ack,"ack_tick":ack}

def task_cases(case,audit):
    b=backend();results=[]
    if case=="stage":
        b.step(300)
        tasks=(("A2",42),("A5",42)); prereq=[]
    elif case=="blocks":
        fixture(b,(BASE,));tasks=(("A3",11),("A4",42));prereq=["base"]
    elif case=="final":
        predicates=(*BASE_PARTS,COVER_STAGE,I1_STAGE,I2_STAGE)
        fixture(b,predicates);tasks=(("A7",11),);prereq=[x.part for x in predicates]
    else: raise ValueError(case)
    safety=SafetySupervisor(b);graph=assembly_graph()
    for task,seed in tasks:
        audit.task=task
        ledger=attempt=None
        if task=="A7":
            ledger=TaskCoordinator(TaskGraph((replace(graph.by_id['A7'],dependencies=()),)),validated_capabilities=(("A7","robot"),))
            attempt=ledger.dispatch('A7','robot',b.snapshot(),held_parts=())
            ctl=robot_task_controller(b,task,seed=seed,attempt_id=attempt.id)
        else: ctl=robot_task_controller(b,task,seed=seed)
        result=drive(b,ctl,safety,ledger,attempt)
        verify(b,graph.by_id[task].completion)
        if ledger is not None:
            ledger.mark_execution_done(attempt.id,b.snapshot())
            for _ in range(251):
                r=ledger.sample(attempt.id,b.snapshot(),held_parts=())
                if r.completed: break
                b.step()
            if not r.completed or ledger.reservations: raise RuntimeError("Final independent dwell failed")
        results.append({"task":task,"seed":seed,**result})
    return {"initial_fixture_preseated_parts":prereq,"tasks":results,"terminal_tick":b.tick}

def stage_pass(r):
    end=r["end"]
    return bool(end is not None and end["status"]["state"]=="completed" and
        r["planned_fk_position_error_m"]<=.005 and r["planned_fk_orientation_error_deg"]<=3 and
        end["actual_position_error_m"]<=.005 and end["actual_orientation_error_deg"]<=3 and
        end["independent_rms_rad"]<=.02 and end["endpoint_joint_max_error_rad"]<=.01 and
        r["actual_limit_excess_rad"]<=1e-5 and not end["live_forbidden_hits"] and
        np.all(np.asarray(r["actual_max_velocity_rad_s_by_joint"])<=VEL+1e-3) and
        np.all(np.asarray(r["planned_max_velocity_rad_s_by_joint"])<=VEL+1e-10) and
        np.all(np.asarray(r["planned_max_acceleration_rad_s2_by_joint"])<=ACC+1e-10))

def adverse():
    from hrc_studio.robot.motion import JointTrajectory
    detour=np.array([-1.2926208576378904,1.6628,.846900793903477,-2.9718,1.8024760874598682,2.128746106815968,-.809834198984588])
    blocked=np.array([.022363646622892475,1.0116092192398147,-.1746594405119084,-1.2090325179002146,-1.0747418543993141,3.224945111908501,2.710435760709408])
    b=backend('assembly_obstacle_v1.xml'); p=JointPlanner(b)
    rejection={}; clear=JointPlanner(backend('assembly_v1.xml'))
    assert not clear.check_configuration(blocked)
    collision=p.check_configuration(blocked); assert collision
    for label,planner,goal in (("colliding_endpoint",p,blocked),("out_of_limit",p,[10.]*7),("blocked_direct_route_no_detours",JointPlanner(b,detour_attempts=0),detour)):
        try: planner.plan(goal)
        except MotionPlanningError as e: rejection[label]=str(e)
        else: raise RuntimeError(f"{label} was incorrectly accepted")
    ik=solve_ik([3.,0.,0.]); assert not ik.success and ik.q is None
    rejection['unreachable_tcp']=ik.reason
    direct_hit=p._edge(p.checker.current_q,detour);assert direct_hit
    trajectory=p.plan(detour,seed=SEEDS['adverse']);assert trajectory.strategy=='detour'
    raw=p._make([p.checker.current_q,blocked],'external')
    try: MotionController(b).start(raw)
    except MotionPlanningError as e: rejection['externally_supplied_invalid_route']=str(e)
    else: raise RuntimeError('Invalid external route was executed')
    c=MotionController(b,record_trace=True);c.start(trajectory)
    while c.state=='running': c.step()
    status=c.status;assert status.state=='completed' and status.rms_error_rad<=.02 and status.error<=.01
    detour_result={"status":asdict(status),"trajectory":asdict(trajectory),"sampled_trace":[asdict(s) for s in c.trace if s.elapsed%25==0 or s.elapsed==1 or s.tick==b.tick]}
    # Cancel a physically executing motion, settle with position hold and use a
    # fresh collision-checked plan from the measured arm state. No qpos reset.
    b=backend('assembly_v1.xml');p=JointPlanner(b); goal=p.checker.current_q+np.array([.25,.15,.05,.1,.05,-.1,.1])
    c=MotionController(b,record_trace=True); c.start(p.plan(goal));
    for _ in range(200): c.step()
    assert c.state=='running'; cancelled=c.cancel();tick=b.tick
    assert c.step().state=='cancelled' and b.tick==tick
    b.step(150)
    fresh=JointPlanner(b).plan(goal);c2=MotionController(b,record_trace=True);c2.start(fresh)
    while c2.state=='running':c2.step()
    end=c2.status;assert end.state=='completed' and end.rms_error_rad<=.02 and end.error<=.01
    return {"rejections":rejection,"obstacle_hits":[asdict(h) for h in collision],"direct_edge_hits":[asdict(h) for h in direct_hit],
            "detour":detour_result,"cancelled":asdict(cancelled),"replan":asdict(fresh),"replanned_end":asdict(end),
            "replan_trace":[asdict(s) for s in c2.trace if s.elapsed%25==0 or s.elapsed==1 or s.tick==b.tick],"passed":True}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--case',choices=tuple(SEEDS),required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    before=hashes();start=time.perf_counter();data={"schema_version":1,"case":args.case,"python":platform.python_version(),"numpy":np.__version__,"mujoco":mujoco.__version__,"seed":SEEDS[args.case],"source_hashes":before}
    audit=Audit()
    try:
        if args.case=='adverse':data.update(adverse())
        else:
            with audit:data.update(task_cases(args.case,audit))
            expected={"stage":18,"blocks":12,"final":18}[args.case]
            data['passed']=len(audit.records)==expected and all(stage_pass(r) for r in audit.records) and not audit.failures and len(audit.holds)==expected//3
    except Exception as e:
        data['passed']=False;data['exception']=f"{type(e).__name__}: {e}"
    data.update(stages=audit.records,grasp_release=audit.holds,planning_failures=audit.failures,source_unchanged=(before==hashes()),wall_seconds=time.perf_counter()-start)
    data['passed']=bool(data['passed'] and data['source_unchanged'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(args.case,'PASS' if data['passed'] else 'FAIL','stages',len(audit.records),'wall',data['wall_seconds'],data.get('exception'))
    raise SystemExit(0 if data['passed'] else 1)
if __name__=='__main__':main()
