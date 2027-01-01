"""Scripted native collision obstacle for the versioned guarded v1 workcell.

This is a trusted environment actor, not a policy action or teleport.  The
scheduler calls prepare_tick before safety measurement, including while robot
and human commands are stopped.  No call advances the authoritative clock.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco as mj
import numpy as np


START_M = (.32, -1.10, 1.17)
END_M = (.32, -.85, 1.17)
MAX_SPEED_MPS = .25
PREFLIGHT_GAP_M = .01


@dataclass(frozen=True, slots=True)
class IntrusionStatus:
    tick: int
    stage: str
    position_m: tuple[float, float, float]
    reason: str


class ObstacleIntrusion:
    """One bounded intrusion, dwell and retreat through the outside aisle.

    Native safety will see the sphere approach the torso proxy, not an
    externally asserted hazard. Intended path enters the stop envelope but
    remains separated, reflected by positive signed geometry distances.
    Unexpected geometry near an endpoint blocks the script at its prior pose.
    This sampled preflight is not swept-volume or certified obstacle safety.
    """

    def __init__(self, backend, *, start_tick: int = 450, approach_ticks: int = 500,
                 hold_ticks: int = 50, retreat_ticks: int = 500):
        values = (start_tick, approach_ticks, hold_ticks, retreat_ticks)
        if any(type(v) is not int for v in values) or start_tick < 300 or min(values[1:]) <= 0:
            raise ValueError("intrusion requires integer start >= 300 and positive phase ticks")
        self.backend=backend
        self.start_tick=start_tick
        self.approach_ticks=approach_ticks
        self.hold_ticks=hold_ticks
        self.retreat_ticks=retreat_ticks
        dt_s=backend.dt_ns/1e9
        self.max_increment_m=MAX_SPEED_MPS*dt_s
        distance=math.dist(START_M,END_M)
        if any(distance/ticks > self.max_increment_m+1e-12 for ticks in (approach_ticks,retreat_ticks)):
            raise ValueError("intrusion path exceeds its declared speed bound")
        model=backend.model
        body=mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,"intrusion_probe")
        geom=mj.mj_name2id(model,mj.mjtObj.mjOBJ_GEOM,"intrusion_probe_geometry")
        if body<0 or geom<0 or int(model.body_mocapid[body])<0 or int(model.geom_bodyid[geom])!=body:
            raise ValueError("required versioned intrusion asset is missing")
        self._mocap=int(model.body_mocapid[body])
        self._geom=geom
        self._others=tuple(i for i in range(model.ngeom) if i!=geom and
                           (model.geom_contype[i] or model.geom_conaffinity[i]))
        if not np.allclose(backend.data.mocap_pos[self._mocap],START_M,atol=1e-12,rtol=0):
            raise ValueError("intrusion must start in its authored initial pose")
        if backend.tick>start_tick:
            raise ValueError("intrusion initialized after its planned start")
        self._position=np.asarray(START_M,dtype=float)
        self._stage="waiting"
        self._reason="clear initial aisle pose"
        self._last_tick=None
        self._events=[]

    @property
    def status(self):
        return IntrusionStatus(self.backend.tick,self._stage,tuple(map(float,self._position)),self._reason)

    @property
    def events(self):
        return tuple(self._events)

    def _set_stage(self,stage,reason):
        changed=stage!=self._stage
        self._stage,self._reason=stage,reason
        if changed:
            self._events.append(self.status)
        return self.status

    def _preflight(self,target):
        model,data=self.backend.model,self.backend.data
        data.mocap_pos[self._mocap]=target
        mj.mj_kinematics(model,data)
        # Conservative check against all physical geoms; broadphase can skip
        # only pairs whose bounding spheres prove a gap. Plane-like geoms have
        # zero radius and still get tested by the native distance function.
        obstacle_radius=float(model.geom_rbound[self._geom])
        center=data.geom_xpos[self._geom]
        for i in self._others:
            radius=float(model.geom_rbound[i])
            if radius>0 and np.linalg.norm(data.geom_xpos[i]-center)>radius+obstacle_radius+PREFLIGHT_GAP_M:
                continue
            distance=float(mj.mj_geomDistance(model,data,self._geom,i,PREFLIGHT_GAP_M,None))
            if not math.isfinite(distance) or distance<PREFLIGHT_GAP_M-1e-9:
                data.mocap_pos[self._mocap]=self._position
                mj.mj_kinematics(model,data)
                return False
        return True

    def prepare_tick(self):
        """Prepare this tick's obstacle pose; authoritative scheduler steps once."""
        tick=self.backend.tick
        if self._last_tick is not None and tick!=self._last_tick+1:
            raise RuntimeError("intrusion requires one preparation per consecutive tick")
        if self._last_tick is None and tick>self.start_tick:
            raise RuntimeError("intrusion missed its planned start tick")
        self._last_tick=tick
        if not np.allclose(self.backend.data.mocap_pos[self._mocap],self._position,atol=1e-12,rtol=0):
            raise RuntimeError("intrusion pose changed outside its trusted controller")
        if self._stage=="blocked":
            return self.status
        relative=tick-self.start_tick
        if relative<0:
            stage,point="waiting",START_M
        elif relative<self.approach_ticks:
            stage="approach"
            alpha=(relative+1)/self.approach_ticks
            point=(1-alpha)*np.asarray(START_M)+alpha*np.asarray(END_M)
        elif relative<self.approach_ticks+self.hold_ticks:
            stage,point="hold",END_M
        elif relative<self.approach_ticks+self.hold_ticks+self.retreat_ticks:
            stage="retreat"
            alpha=(relative-self.approach_ticks-self.hold_ticks+1)/self.retreat_ticks
            point=(1-alpha)*np.asarray(END_M)+alpha*np.asarray(START_M)
        else:
            stage,point="complete",START_M
        target=np.asarray(point,dtype=float)
        increment=float(np.linalg.norm(target-self._position))
        if increment>self.max_increment_m+1e-12:
            raise RuntimeError("intrusion command would exceed one-tick bound")
        if increment>1e-12:
            if not self._preflight(target):
                return self._set_stage("blocked","native endpoint gap too small; pose retained")
            self._position=target
        return self._set_stage(stage,"scripted native obstacle pose")
