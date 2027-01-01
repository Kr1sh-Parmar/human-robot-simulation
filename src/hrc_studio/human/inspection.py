"""Native shared-clock, idealized geometric/contact inspection of A8.

This is a trusted synthetic inspection sensor, not simulated vision or a
biomechanical representation of human eyesight. The proxy's empty hand moves
to two non-contact inspection stations near the assembly. Body transforms,
contact/support forces and settling velocities are sampled from native
physics. The separately reserved task still needs coordinator acknowledgement
and verification of its physical completion window.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from ..task.graph import FULL_ASSEMBLY
from ..task.verification import verify_placement
from ..task.workspace import is_human_parked
from .motion import HumanMotion


@dataclass(frozen=True, slots=True)
class PartInspection:
    part: str
    position_error_m: float | None
    angle_error_rad: float | None
    linear_speed_mps: float | None
    angular_speed_radps: float | None
    support_forces_n: tuple[tuple[str, float], ...]
    passed: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class StationInspection:
    station: str
    tick: int
    wrist_m: tuple[float, float, float]
    consecutive_valid_samples: int
    dwell_ns: int
    parts: tuple[PartInspection, ...]


@dataclass(frozen=True, slots=True)
class InspectionStatus:
    state: str
    stage: str
    reason: str
    tick: int
    held_parts: tuple[str, ...]
    inspection_verified: bool
    observations: tuple[StationInspection, ...]

    @property
    def terminal(self):
        return self.state in {"completed", "failed", "cancelled"}


class _InspectionFailure(RuntimeError):
    pass


def inspect_parts(snapshot, held_parts=()) -> tuple[PartInspection, ...]:
    """Measure the eight assembly components, not merely the top cover.

    Transform target poses relative to the actual reference body, and expose
    measured support loads alongside the independent physical predicates. This
    is trusted task-executor data; it must never be an input to policy scores.
    """
    bodies = {b.body_id: b for b in snapshot.body_states}
    results = []
    for target in FULL_ASSEMBLY:
        check = verify_placement(target, snapshot, held_parts=frozenset(held_parts))
        part, ref = bodies.get(target.part), bodies.get(target.reference)
        pos_error = angle_error = linear = angular = None
        if part is not None and ref is not None:
            # Translate expected offset through actual reference orientation.
            ref_quat=np.asarray(ref.orientation_wxyz,dtype=float)
            rotation=np.empty(9,dtype=float)
            mj.mju_quat2Mat(rotation,ref_quat)
            expected=np.asarray(ref.position_m)+rotation.reshape(3,3)@np.asarray(target.offset_m)
            pos_error=float(np.linalg.norm(np.asarray(part.position_m)-expected))
            desired=np.empty(4,dtype=float)
            mj.mju_mulQuat(desired,ref_quat,np.asarray(target.rotation_wxyz,dtype=float))
            q=np.asarray(part.orientation_wxyz,dtype=float)
            cosine=abs(float(np.dot(desired,q)/np.linalg.norm(desired)/np.linalg.norm(q)))
            angle_error=2*math.acos(min(1.,cosine))
            linear=math.hypot(*part.linear_velocity_mps)
            angular=math.hypot(*part.angular_velocity_radps)
        forces=[]
        for support in target.required_supports:
            total=sum(float(c.normal_force_n or 0.) for c in snapshot.contacts
                      if {c.body_a,c.body_b}=={target.part,support}
                      and c.distance_m<=.001 and (c.normal_force_n or 0.)>0.)
            forces.append((support,total))
        results.append(PartInspection(target.part,pos_error,angle_error,linear,angular,
                                      tuple(forces),check.passed,check.reasons))
    return tuple(results)


class HumanInspectionController:
    """A8 controller; only its scheduler can advance the native clock."""

    task_id="A8"
    STATION_DWELL_NS=250_000_000
    MAX_DURATION_NS=45_000_000_000

    def __init__(self, backend, motion: HumanMotion | None = None):
        self.backend=backend
        self.motion=motion or HumanMotion(backend)
        if self.motion.backend is not backend:
            raise ValueError("Inspection motion must share the backend")
        if self.motion.held_parts:
            raise ValueError("Inspection requires an empty human hand")
        self._state="running"
        self._stage="ready"
        self._reason=""
        self._pending_tick=None
        self._expected_tick=backend.tick
        self._start_tick=backend.tick
        self._verified=False
        self._observations=[]
        self._generator=self._execute()

    @property
    def held_parts(self):
        return self.motion.held_parts

    @property
    def inspection_verified(self):
        # Cancellation or failed clock proof invalidates inspection even if
        # one or both stations had been sampled successfully earlier.
        return self._verified and self._state=="completed"

    @property
    def status(self):
        return InspectionStatus(self._state,self._stage,self._reason,self.backend.tick,
                                self.held_parts,self.inspection_verified,
                                tuple(self._observations))

    def set_speed_factor(self, factor: float):
        self.motion.set_speed_factor(factor)

    def _fail(self, reason):
        self._state,self._reason="failed",str(reason)
        self._verified=False
        self._pending_tick=None
        self._generator.close()
        return self.status

    def cancel(self, reason="Cancelled by supervisor"):
        if not self.status.terminal:
            self._state,self._reason="cancelled",str(reason)
            self._verified=False
            self._pending_tick=None
            self._generator.close()
        return self.status

    def _runtime_error(self):
        if self.held_parts:
            return "Unexpected grip during non-contact inspection"
        if self.motion._runtime_collision():
            return "Unexpected human contact during inspection"
        if (self.backend.tick-self._start_tick)*self.backend.dt_ns>self.MAX_DURATION_NS:
            return "Inspection exceeded bounded duration"
        return None

    def prepare_tick(self):
        if self.status.terminal:
            return False
        if self._pending_tick is not None:
            raise RuntimeError("finish_tick is required before another command")
        if self.backend.tick!=self._expected_tick:
            self._fail("Physics advanced outside inspection controller")
            return False
        if reason:=self._runtime_error():
            self._fail(reason)
            return False
        try:
            next(self._generator)
        except StopIteration:
            if not self._verified:
                self._fail("Incomplete physical inspection")
                return False
            self._state,self._stage="completed","done"
            self._reason="Two non-contact stations inspected; assembly measured valid at safe return"
            return False
        except _InspectionFailure as exc:
            self._fail(exc)
            return False
        self._pending_tick=self.backend.tick+1
        return True

    def finish_tick(self):
        if self._pending_tick is None:
            if self.status.terminal:
                return self.status
            raise RuntimeError("prepare_tick is required before finish_tick")
        if self.backend.tick != self._pending_tick:
            return self._fail("Expected exactly one authoritative physics tick")
        self._expected_tick=self.backend.tick
        self._pending_tick=None
        if reason:=self._runtime_error():
            return self._fail(reason)
        return self.status

    prepare=prepare_tick
    post_step=finish_tick

    def _move(self, target, stage):
        self._stage=stage
        result=yield from self.motion.iter_move_to(target,shared_clock=True)
        if not result.success:
            raise _InspectionFailure(f"{stage}: {result.reason}")

    def _sample(self, station, count, elapsed):
        parts=inspect_parts(self.backend.snapshot(),self.held_parts)
        observation=StationInspection(station,self.backend.tick,
                           tuple(float(x) for x in self.motion.wrist),count,elapsed,parts)
        # Reject on any out-of-tolerance, missing support, excess movement or
        # unexpected contact. Never discard the failing component's evidence.
        if not all(p.passed for p in parts):
            self._observations.append(observation)
            raise _InspectionFailure(f"{station}: "+"; ".join(r for p in parts for r in p.reasons))
        return observation

    def _station(self, name, target):
        yield from self._move(target,"approach_"+name)
        self._stage="inspect_"+name
        start=self.backend.tick
        count=0
        while True:
            # The motion must actually have reached this non-contact station.
            if np.linalg.norm(self.motion.wrist-target)>.005:
                raise _InspectionFailure(f"{name}: inspection station not reached")
            elapsed=(self.backend.tick-start)*self.backend.dt_ns
            count+=1
            record=self._sample(name,count,elapsed)
            if elapsed>=self.STATION_DWELL_NS:
                self._observations.append(record)
                return
            yield None

    def _execute(self):
        self._stage="check_prerequisite"
        if not is_human_parked(self.backend):
            raise _InspectionFailure("Inspection requires verified human idle pose")
        self._sample("precondition",1,0)
        # Native base reference for the inspection station centers. The
        # recipe is limited to the validated nominal assembly workcell.
        bid=mj.mj_name2id(self.backend.model,mj.mjtObj.mjOBJ_BODY,"base")
        if bid<0:
            raise _InspectionFailure("Missing assembly base")
        base=np.asarray(self.backend.data.xpos[bid],dtype=float).copy()
        if self.motion.wrist[2]<.9:
            yield from self._move([.08,-.59,.90],"approach_ready")
        yield from self._move([.08,-.59,1.08],"approach_ready")
        yield from self._move([.08,-.44,1.15],"approach_ready")
        left=base+np.array([-.085,-.075,.22])
        right=base+np.array([.085,-.075,.22])
        yield from self._station("front_left",left)
        yield from self._station("front_right",right)
        yield from self._move([.08,-.44,1.15],"retreat")
        yield from self._move([.08,-.59,1.08],"park")
        if not is_human_parked(self.backend):
            raise _InspectionFailure("Human park pose not verified after inspection")
        self._stage="final_check"
        self._observations.append(self._sample("park_recheck",1,0))
        self._verified=True
