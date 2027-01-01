"""Contact-based robot pick/place on the Panda assembly workcell.

No live body pose, velocity, equality, external force, or mass edits are used.
Planning checks sampled robot geometry and the carried rigid-body hypothesis in
scratch state. Actual contact/friction and actuator dynamics determine success.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Callable
import numpy as np
import mujoco

from .ik import solve_ik
from .motion import JointPlanner, MotionController, MotionPlanningError, JointCollisionChecker, LOW, HIGH
from .panda import PandaNativeModel, TCP_TRANSLATION_M


@dataclass(frozen=True, slots=True)
class PickPlaceSpec:
    object_name: str = "cover"
    grasp_site: str = "grasp_cover"
    source_support: str = "cover_source"
    destination_site: str = "target_cover_stage"
    destination_support: str = "cover_jig"
    yaw_rad: float = 0.0
    lift_height_m: float = .072
    approach_height_m: float = .068
    placement_clearance_m: float = .002
    pose_tolerance_m: float = .010
    angle_tolerance_rad: float = math.radians(5.)
    stable_seconds: float = .5
    max_seconds: float = 60.
    closing_command: float = 0.0
    opening_command: float = 255.0
    # A profile may choose a higher grasp TCP than the authored grasp-site
    # centre, e.g. to grip the upper faces of a block rather than its guides.
    # This is an approach/target offset, not a live pose/geometry change.
    grasp_tcp_z_offset_m: float = 0.0
    # Destination site owner can differ from supporting contacts, e.g. a
    # cover's target is attached to the base frame but seats on two blocks.
    # Empty keeps the original single-support semantics.
    destination_contact_supports: tuple[str, ...] = ()

    def __post_init__(self):
        if not all(isinstance(v,str) and v for v in
                   (self.object_name,self.grasp_site,self.source_support,
                    self.destination_site,self.destination_support)):
            raise ValueError("Named physical bodies/sites required")
        names=self.destination_contact_supports
        if (type(names) is not tuple or not all(isinstance(name,str) and name for name in names)
                or len(set(names))!=len(names) or self.object_name in names):
            raise ValueError("Named distinct destination contact supports required")
        numeric=(self.yaw_rad,self.lift_height_m,self.approach_height_m,self.placement_clearance_m,
                 self.pose_tolerance_m,self.angle_tolerance_rad,self.stable_seconds,self.max_seconds,self.closing_command,
                 self.opening_command,self.grasp_tcp_z_offset_m)
        if not all(math.isfinite(v) for v in numeric):
            raise ValueError("Nonfinite manipulation parameter")
        if (not .03 <= self.lift_height_m <= .20 or not .03 <= self.approach_height_m <= .20
                or not 0 <= self.placement_clearance_m <= .01 or not 0 < self.pose_tolerance_m <= .02
                or not 0 < self.angle_tolerance_rad <= .2 or self.stable_seconds < .5
                or self.stable_seconds > 5 or self.max_seconds <= 0
                or not 0 <= self.closing_command <= self.opening_command <= 255
                or self.opening_command <= 0
                or not -.02 <= self.grasp_tcp_z_offset_m <= .02):
            raise ValueError("Invalid manipulation geometry/timing bounds")


@dataclass(frozen=True, slots=True)
class ManipulationStatus:
    state: str
    stage: str
    tick: int
    reason: str
    left_normal_n: float
    right_normal_n: float
    max_lift_m: float
    placement_error_m: float
    placement_angle_rad: float
    stable_ticks: int

    @property
    def terminal(self) -> bool:
        return self.state in {"completed","failed","cancelled"}


@dataclass(frozen=True, slots=True)
class StageEvent:
    tick: int
    stage: str
    reason: str


def _pose(d, body_id):
    mat=np.eye(4)
    mat[:3,3]=d.xpos[body_id]
    mat[:3,:3]=d.xmat[body_id].reshape(3,3)
    return mat


def _angle(a,b):
    return math.acos(float(np.clip((np.trace(a.T@b)-1)*.5,-1,1)))


class PickPlaceController:
    """Repeatable asynchronous staged contact manipulation for named rigid parts.

    Validated profiles include the nominal cover source-to-jig transfer and
    block seating operations against a previously seated base.
    It uses bounded sampled planning, single-tick native feedback, explicit
    bilateral finger contact and actual supported/settled destination predicates.
    A missing grasp triggers bounded open-and-retreat recovery; carrying failures
    stop with position hold and preserve the gripper command.
    """
    def __init__(self, backend, spec: PickPlaceSpec | None = None, *, seed: int=11):
        self.backend=backend
        self.spec=spec or PickPlaceSpec()
        self.seed=int(seed)
        self.model=backend.model
        self.data=backend.data
        self.robot=PandaNativeModel(self.model,prefix="panda_")
        self.arm=list(self.robot.arm_qpos_indices)
        self.dofs=list(self.robot.arm_dof_indices)
        self.act=list(self.robot.arm_actuator_ids)
        self.gripper=self.robot.gripper_actuator_id
        self.fingers=self.robot.finger_body_ids
        self.robot_bodies=frozenset((*self.robot.link_ids,self.robot.hand_body_id,*self.fingers))
        self.object=self._id(mujoco.mjtObj.mjOBJ_BODY,self.spec.object_name)
        self.source=self._id(mujoco.mjtObj.mjOBJ_BODY,self.spec.source_support)
        self.destination=self._id(mujoco.mjtObj.mjOBJ_BODY,self.spec.destination_support)
        self.destination_contacts=frozenset(self._id(mujoco.mjtObj.mjOBJ_BODY,name)
            for name in (self.spec.destination_contact_supports or (self.spec.destination_support,)))
        self.grasp=self._id(mujoco.mjtObj.mjOBJ_SITE,self.spec.grasp_site)
        self.target=self._id(mujoco.mjtObj.mjOBJ_SITE,self.spec.destination_site)
        if self.model.site_bodyid[self.grasp]!=self.object or self.model.site_bodyid[self.target]!=self.destination:
            raise ValueError("Grasp and destination sites must belong to their designated bodies")
        ids=[j for j in range(self.model.njnt) if self.model.jnt_bodyid[j]==self.object and
             self.model.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE]
        if len(ids)!=1:
            raise ValueError("Manipulated object must have one physical free joint")
        self.object_qpos=int(self.model.jnt_qposadr[ids[0]])
        self.object_dof=int(self.model.jnt_dofadr[ids[0]])
        self.scratch=mujoco.MjData(self.model)
        self.dt=backend.dt_ns/1e9
        self.start_tick=backend.tick
        self.expected_tick=backend.tick
        self.initial_pos=self.data.xpos[self.object].copy()
        self.initial_grasp=self.data.site_xpos[self.grasp].copy()
        self.initial_grasp[2]+=self.spec.grasp_tcp_z_offset_m
        self.target_pos=self.data.site_xpos[self.target].copy()
        self.target_rotation=self.data.site_xmat[self.target].reshape(3,3).copy()
        self.initial_rotation=self.data.xmat[self.object].reshape(3,3).copy()
        self.grasp_offset=self.initial_grasp-self.initial_pos
        a=self.spec.yaw_rad
        self.rotation=np.array([[math.cos(a),math.sin(a),0],
                                [math.sin(a),-math.cos(a),0],[0,0,-1.]])
        self.base=_pose(self.data,self.robot.link_ids[0])
        self._stage="approach"
        self._state="running"
        self.reason=""
        self.events=[StageEvent(backend.tick,"approach","Started physical transfer")]
        self._motion=None
        self._hold=self.data.qpos[self.arm].copy()
        self._stage_ticks=0
        self._stable=0
        self._lift=0.
        self._grip=self.spec.opening_command
        self._grasped=False
        self._held_latched=False
        self._lost_ticks=0
        self._hold_checker=JointCollisionChecker(backend,prefix="panda_",allowed_contacts=self._finger_pairs(),penetration_tolerance_m=1e-5)
        self._prepared = None
        self._speed_factor = 1.0
        # Set an initially open gripper; shared scheduler owns physics ticks.
        self._set_gripper(self.spec.opening_command)

    def set_speed_factor(self, factor: float) -> None:
        """Scale arm trajectory progression without changing grasp timing.

        The safety supervisor owns stop/cancellation (factor zero). This
        wrapper propagates a nonzero fractional speed to every new or active
        native arm trajectory. Gripper close/open holds retain their validated
        nominal duration and the operation timeout stays in simulation time.
        """
        if type(factor) not in (int,float) or not math.isfinite(factor) or not 0 < factor <= 1.:
            raise ValueError("Robot arm speed factor must be in (0,1]")
        if self._prepared is not None:
            raise RuntimeError("Cannot change speed factor during a prepared tick")
        self._speed_factor=float(factor)
        if self._motion is not None:
            self._motion.set_speed_factor(self._speed_factor)

    def _id(self,kind,name):
        value=mujoco.mj_name2id(self.model,kind,name)
        if value<0:
            raise ValueError(f"Unknown physical name: {name}")
        return value

    def _set_gripper(self,value):
        self._grip=float(value)
        ctrl=self.data.ctrl.copy()
        ctrl[self.gripper]=self._grip
        self.backend.set_controls(ctrl)

    def _body_name(self,n):
        return self.model.body(int(n)).name

    def _finger_pairs(self):
        return tuple((self._body_name(f),self.spec.object_name) for f in self.fingers)

    def _contact_forces(self):
        out={f:0. for f in self.fingers}
        support=0.
        unintended=[]
        wrench=np.zeros(6)
        for i in range(self.data.ncon):
            c=self.data.contact[i]
            a,b=(int(self.model.geom_bodyid[g]) for g in (c.geom1,c.geom2))
            if self.object not in (a,b) or c.efc_address<0:
                continue
            other=b if a==self.object else a
            mujoco.mj_contactForce(self.model,self.data,i,wrench)
            force=max(0.,float(wrench[0]))
            if other in out:
                out[other]+=force
            elif other in self.destination_contacts:
                support+=force
                if self._stage in ("lift","transport") and (force>.03 or float(c.dist)<-.0001):
                    unintended.append(self._body_name(other))
            elif other==self.source:
                if self._stage in ("transport","lower","open","retreat","settle") and (force>.03 or float(c.dist)<-.0001):
                    unintended.append(self._body_name(other))
            elif force>.03 or float(c.dist)<-.0001:
                unintended.append(self._body_name(other))
        return out[self.fingers[0]],out[self.fingers[1]],support,unintended

    def _tcp(self):
        hand=_pose(self.data,self.robot.hand_body_id)
        return hand[:3,3]+hand[:3,:3]@np.asarray(TCP_TRANSLATION_M)

    @property
    def status(self):
        l,r,_,_=self._contact_forces()
        pose_error=float(np.linalg.norm(self.data.xpos[self.object]-self.target_pos))
        angle=_angle(self.data.xmat[self.object].reshape(3,3),self.target_rotation)
        return ManipulationStatus(self._state,self._stage,self.backend.tick,self.reason,l,r,
                                  self._lift,pose_error,angle,self._stable)

    @property
    def held_parts(self) -> tuple[str, ...]:
        """Conservative custody: retain a contacted part until verified release.

        Partial closing contact also reserves the part; loss of grasp or a stop
        does not make a potentially retained/dropped part available to others.
        This reports custody, not proof of a successful lift or placement.
        """
        if self._held_latched:
            return (self.spec.object_name,)
        if self._grip<self.spec.opening_command and max(self._contact_forces()[:2])>=.05:
            return (self.spec.object_name,)
        return ()

    def _latch_custody(self):
        self._held_latched=bool(self.held_parts)

    def _advance_stage(self,name,reason=""):
        self._stage=name
        self._stage_ticks=0
        self._motion=None
        self._hold=np.clip(self.data.qpos[self.arm].copy(),LOW,HIGH)
        self.events.append(StageEvent(self.backend.tick,name,reason))

    def _finish(self,state,reason):
        self._latch_custody()
        if self._motion is not None:
            self._motion.cancel()
        self._state=state
        self.reason=reason
        self._prepared=None
        self.events.append(StageEvent(self.backend.tick,state,reason))
        return self.status

    def cancel(self):
        if self._state=="running":
            return self._finish("cancelled","Stop/position hold; gripper preserved")
        return self.status

    def _abort(self,reason,recover=False):
        if recover and not self._grasped and self._stage not in ("recovery_retreat","recovery_open"):
            self.reason=reason
            self._advance_stage("recovery_open",reason)
        else:
            self._finish("failed",reason+"; stop/position hold, gripper preserved")

    def _hold_prepare(self,gripper):
        # Native bounded position servo plus gravity/bias compensation.
        ctrl=self.data.ctrl.copy()
        gains=self.model.actuator_gainprm[self.act,0]
        torque=self.data.qfrc_bias[self.dofs]-self.data.qfrc_passive[self.dofs]
        ctrl[self.act]=np.clip(self._hold+torque/gains,LOW,HIGH)
        ctrl[self.gripper]=gripper
        self._grip=gripper
        self.backend.set_controls(ctrl)

    def _hold_verify(self):
        hits=self._hold_checker.check_live()
        if hits:
            raise RuntimeError(f"Unexpected hold contact {hits[0].body_a}/{hits[0].body_b}")
        q=self.data.qpos[self.arm]
        if np.any(q<LOW-1e-5) or np.any(q>HIGH+1e-5):
            raise RuntimeError("Actual joint limit exceeded during hold")

    def _payload_clear(self,trajectory,allowed_supports):
        """Sample hypothesized rigid carry pose in scratch only, before execution."""
        relative=np.linalg.inv(_pose(self.data,self.robot.hand_body_id))@_pose(self.data,self.object)
        for first,last in zip(trajectory.waypoints[:-1],trajectory.waypoints[1:],strict=True):
            first,last=np.asarray(first),np.asarray(last)
            count=max(1,int(math.ceil(np.max(np.abs(last-first))/.01)))
            for i in range(count+1):
                d=self.scratch
                d.qpos[:]=self.data.qpos
                d.qvel[:]=0.
                d.mocap_pos[:]=self.data.mocap_pos
                d.mocap_quat[:]=self.data.mocap_quat
                d.qpos[self.arm]=first+(last-first)*(i/count)
                mujoco.mj_kinematics(self.model,d)
                payload=_pose(d,self.robot.hand_body_id)@relative
                quat=np.empty(4);mujoco.mju_mat2Quat(quat,payload[:3,:3].ravel())
                d.qpos[self.object_qpos:self.object_qpos+7]=np.r_[payload[:3,3],quat]
                mujoco.mj_forward(self.model,d)
                for c in d.contact:
                    a,b=(int(self.model.geom_bodyid[g]) for g in (c.geom1,c.geom2))
                    if self.object not in (a,b):
                        continue
                    other=b if a==self.object else a
                    if other in self.fingers or other in allowed_supports:
                        continue
                    if c.dist<-.00025:
                        raise MotionPlanningError(f"Predicted payload interference with {self._body_name(other)}")

    def _motion_destination(self):
        source=self.initial_grasp.copy()
        top=source+np.array([0.,0.,self.spec.lift_height_m])
        target=self.target_pos+self.grasp_offset+np.array([0.,0.,self.spec.placement_clearance_m])
        return {
            "approach":source+np.array([0.,0.,self.spec.approach_height_m]),
            "descend":source,
            "lift":top,
            "transport":target+np.array([0.,0.,self.spec.lift_height_m-self.spec.placement_clearance_m]),
            "lower":target,
            "retreat":target+np.array([0.,0.,self.spec.lift_height_m]),
            "recovery_retreat":source+np.array([0.,0.,self.spec.approach_height_m]),
        }[self._stage]

    def _plan(self):
        stage=self._stage
        target=self._motion_destination()
        q0=np.clip(self.data.qpos[self.arm].copy(),LOW,HIGH)
        # Open approach/descend must leave the source untouched. For carrying,
        # static planning ignores the target as it will move with the gripper;
        # the separate scratch payload trajectory and live checks enforce contact.
        allowed=(tuple((self._body_name(r),self.spec.object_name) for r in sorted(self.robot_bodies))
                 if self._grasped else self._finger_pairs() if stage in {"retreat","recovery_retreat"} else ())
        reasons=[]
        trajectory=None
        # Branch selection includes path feasibility, rather than stopping after
        # the first kinematically feasible endpoint. Two bounded passes: direct
        # first; then one deterministic fallback seed with finite detour budget.
        for branch_seed,attempts,restarts in ((self.seed,0,20),(11,24,8)):
            planner=JointPlanner(self.backend,prefix="panda_",allowed_contacts=allowed,
                                 speed_scale=.38 if stage=="approach" else .24,
                                 acceleration_scale=.30,resolution_rad=.015,detour_attempts=attempts,
                                 max_samples=8000,penetration_tolerance_m=1e-5)
            accepted=[]
            def feasible(q):
                if not bool(np.all(np.asarray(q)>LOW+.012) and np.all(np.asarray(q)<HIGH-.012)):
                    return False
                try:
                    candidate=planner.plan(q,start=q0,seed=branch_seed)
                    if self._grasped:
                        supports=(self.source,) if stage=="lift" else self.destination_contacts if stage=="lower" else ()
                        self._payload_clear(candidate,supports)
                    accepted.append(candidate)
                    return True
                except (ValueError,RuntimeError) as exc:
                    reasons.append(str(exc))
                    return False
            solution=solve_ik(target,self.rotation,initial_q=q0,base_transform=self.base,
                              position_tolerance=.00015,orientation_tolerance=.002,seed=branch_seed,
                              joint_margin_rad=.013,restarts=restarts,max_iterations=160,feasibility=feasible)
            if solution.success and accepted:
                trajectory=accepted[-1]
                break
        if trajectory is None:
            detail=reasons[-1] if reasons else solution.reason
            raise MotionPlanningError(f"{stage}: no feasible IK/path after bounded branch selection; {detail}")
        # Slow, minimum duration for sensitive vertical and carried motion while
        # preserving all declared joint velocity and acceleration upper bounds.
        minimum={"approach":3.,"descend":1.2,"lift":1.5,"transport":2.5,
                 "lower":1.5,"retreat":1.5,"recovery_retreat":1.5}[stage]
        if trajectory.duration_s < minimum:
            from .motion import JointTrajectory
            scale=minimum/trajectory.duration_s
            trajectory=JointTrajectory(trajectory.waypoints,tuple(math.ceil(t*scale) for t in trajectory.segment_ticks),
                                       trajectory.dt_ns,trajectory.collision_resolution_rad,
                                       trajectory.collision_samples,trajectory.strategy)
        self._motion=MotionController(self.backend,prefix="panda_",allowed_contacts=allowed,
                                      endpoint_tolerance_rad=.0015,tracking_tolerance_rad=.10,
                                      settle_timeout_s=2.,penetration_tolerance_m=1e-5)
        self._motion.start(trajectory)
        if self._speed_factor != 1.:
            self._motion.set_speed_factor(self._speed_factor)
        self.events.append(StageEvent(self.backend.tick,stage,f"{trajectory.strategy}; {trajectory.total_ticks} ticks"))

    def _runtime_payload_ok(self):
        l,r,_,bad=self._contact_forces()
        if bad:
            self._abort("Unintended object contact: "+",".join(sorted(set(bad))))
            return False
        # No indefinite contact loss allowed. During slow lift/transport a brief
        # intermittent constraint drop is tolerated for 0.06 s.
        if self._grasped:
            self._lost_ticks = self._lost_ticks+1 if min(l,r)<.05 else 0
            if self._lost_ticks*self.dt>.06:
                self._abort("Lost bilateral physical grasp")
                return False
            if self._stage=="transport" and self.data.xpos[self.object,2]<self.initial_pos[2]+.03:
                self._abort("Payload dropped below carry height")
                return False
        return True

    def _stable_pose(self):
        l,r,support,bad=self._contact_forces()
        v=self.data.qvel[self.object_dof:self.object_dof+6]
        status=self.status
        supported=True
        if len(self.destination_contacts)>1:
            # For a multi-support target, require real positive native normal
            # force on every declared support, not just a positive total.
            loaded=set()
            wrench=np.zeros(6)
            for i in range(self.data.ncon):
                c=self.data.contact[i]
                a,b=(int(self.model.geom_bodyid[g]) for g in (c.geom1,c.geom2))
                if self.object not in (a,b) or c.efc_address<0:
                    continue
                other=b if a==self.object else a
                if other in self.destination_contacts:
                    mujoco.mj_contactForce(self.model,self.data,i,wrench)
                    if wrench[0]>1e-8:
                        loaded.add(other)
            supported=self.destination_contacts.issubset(loaded)
        return (supported and not bad and max(l,r)<.02 and support>.1 and
                status.placement_error_m <= self.spec.pose_tolerance_m and
                status.placement_angle_rad <= self.spec.angle_tolerance_rad and
                np.linalg.norm(v[:3])<.02 and np.linalg.norm(v[3:])<.10)

    def prepare_tick(self) -> bool:
        """Prepare native command for one shared physical tick, never step."""
        if self._prepared is not None:
            raise RuntimeError("Manipulation tick already prepared")
        if self._state!="running":
            return False
        if self.backend.tick!=self.expected_tick:
            self._finish("failed","Physics advanced outside manipulation controller")
            return False
        if (self.backend.tick-self.start_tick)*self.dt>self.spec.max_seconds:
            self._finish("failed","Bounded physical operation timeout")
            return False
        self._lift=max(self._lift,float(self.data.xpos[self.object,2]-self.initial_pos[2]))
        stage=self._stage
        moving=stage in {"approach","descend","lift","transport","lower","retreat","recovery_retreat"}
        try:
            if moving:
                if self._motion is None:
                    self._plan()
                if not self._motion.prepare_tick():
                    self._abort(self._motion.status.reason or "Motion could not prepare")
                    return False
            else:
                if stage=="open":
                    self._grasped=False
                command=self.spec.closing_command if stage=="close" else self.spec.opening_command
                self._hold_prepare(command)
            self._prepared=(self.backend.tick, stage, moving)
            return True
        except (ValueError,RuntimeError) as exc:
            self.expected_tick=self.backend.tick
            self._abort(str(exc))
            return False

    def finish_tick(self):
        """Consume one shared backend advance; verify measured outcomes."""
        if self._prepared is None:
            raise RuntimeError("No manipulation tick prepared")
        tick,stage,moving=self._prepared
        self._prepared=None
        if self.backend.tick!=tick+1:
            return self._finish("failed","Expected exactly one shared physics tick")
        self.expected_tick=self.backend.tick
        try:
            self._latch_custody()
            if moving:
                result=self._motion.finish_tick()
                if result.state=="failed":
                    self._abort(result.reason)
                elif self._runtime_payload_ok() and result.state=="completed":
                    old=stage
                    if old=="lift" and self._lift<.06:
                        self._abort("No verified physical lift")
                    elif old=="recovery_retreat":
                        self._finish("failed",self.reason+"; open/retreat recovery completed")
                    else:
                        self._advance_stage({"approach":"descend","descend":"close","lift":"transport","transport":"lower",
                                             "lower":"open","retreat":"settle"}[old],"Trajectory endpoint verified")
                return self.status
            self._hold_verify()
            self._stage_ticks+=1
            l,r,_,bad=self._contact_forces()
            if bad:
                self._abort("Unexpected object contact: "+",".join(sorted(set(bad))))
            elif stage=="close" and self._stage_ticks*self.dt>=1.5:
                if min(l,r)>=.1:
                    self._grasped=True
                    self._lost_ticks=0
                    self._advance_stage("lift","Bilateral finger forces verified")
                else:
                    self._abort("Missing bilateral physical grasp",recover=True)
            elif stage=="open" and self._stage_ticks*self.dt>=1.0:
                if max(l,r)<.02:
                    self._held_latched=False
                    self._advance_stage("retreat","Finger forces released")
                else:
                    self._abort("Gripper did not release")
            elif stage=="recovery_open" and self._stage_ticks*self.dt>=1.0:
                if max(l,r)<.02:
                    self._held_latched=False
                    self._advance_stage("recovery_retreat","Open gripper after failed grasp")
                else:
                    self._finish("failed",self.reason+"; recovery release failed")
            elif stage=="settle":
                self._stable=self._stable+1 if self._stable_pose() else 0
                if self._stable*self.dt>=self.spec.stable_seconds and self._lift>=.06:
                    self._finish("completed","Lift, bilateral contact, release, target pose and stable support verified")
                elif self._stage_ticks*self.dt>3.:
                    self._finish("failed","Placement did not satisfy stable physical postcondition")
        except (ValueError,RuntimeError) as exc:
            self.expected_tick=self.backend.tick
            self._abort(str(exc))
        return self.status

    def step(self):
        """Compatibility single-controller execution of one physical tick."""
        if self.prepare_tick():
            self.backend.step()
            return self.finish_tick()
        return self.status

    def run(self, *, on_step: Callable[[ManipulationStatus],None]|None=None):
        while self._state=="running":
            status=self.step()
            if on_step is not None:
                on_step(status)
        return self.status


class CoverTransfer(PickPlaceController):
    """The nominal physical cover-transfer experimental profile."""


ROBOT_SINGLE_TRANSFER_TASKS = ("A2", "A3", "A4")


def robot_task_spec(task_id: str) -> PickPlaceSpec:
    """Nominal task-to-geometry mapping for physically tested single transfers.

    A3/A4 require an already seated base (enforced by the trusted scheduler's
    task preconditions). Upper-block grasp offsets avoid the guide surfaces.
    This is a profile capability, not proof of arbitrary approach clearance or
    multi-agent safety. Missing task IDs fail closed.
    """
    if task_id == "A2":
        return PickPlaceSpec()
    if task_id in ("A3", "A4"):
        part = {"A3": "left_block", "A4": "right_block"}[task_id]
        return PickPlaceSpec(object_name=part, grasp_site="grasp_"+part,
                             source_support="part_tray", destination_site="target_"+part,
                             destination_support="base", pose_tolerance_m=.005,
                             grasp_tcp_z_offset_m=.010)
    raise ValueError(f"No tested single-transfer robot recipe for {task_id}")




