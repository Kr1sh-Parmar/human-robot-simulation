"""Trusted, deterministic opt-in disruptions for native workcell experiments.

Availability is administrative admission (not teleporting a human); an active
worker finishes/recovers before going unavailable. Gripper faults override the
actual prepared actuator command only in the declared close stage. No outcomes,
body positions, or task credit can be fabricated by these actors.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from ..core.rng import KeyedRNG


def _probability(value, name, upper=1.):
    if type(value) not in (int,float) or not math.isfinite(value) or not 0 <= value <= upper:
        raise ValueError(f"{name} must be finite in [0,{upper}]")
    return float(value)


@dataclass(frozen=True, slots=True)
class GraspFaultSpec:
    tasks: tuple[str,...]
    attempts: tuple[int,...]
    probability: float

    @classmethod
    def parse(cls, raw):
        if not isinstance(raw,dict) or set(raw)!={'tasks','attempts','probability'}:
            raise ValueError('robot_grasp_fault requires tasks, attempts, probability')
        tasks=raw['tasks']; attempts=raw['attempts']
        if not isinstance(tasks,list) or not tasks or any(type(t) is not str or t not in ('A2','A3','A4') for t in tasks) or len(tasks)!=len(set(tasks)):
            raise ValueError('fault tasks must be unique validated single-part robot tasks A2/A3/A4')
        if not isinstance(attempts,list) or not attempts or any(type(a) is not int or not 1<=a<=2 for a in attempts) or len(attempts)!=len(set(attempts)):
            raise ValueError('fault attempts must be unique integers 1 or 2')
        return cls(tuple(tasks),tuple(attempts),_probability(raw['probability'],'robot_grasp_fault probability'))


def parse_absences(raw, max_steps):
    if not isinstance(raw,list): raise ValueError('human_absences must be a list of [start_tick,end_tick]')
    windows=[]
    for pair in raw:
        if not isinstance(pair,list) or len(pair)!=2 or any(type(t) is not int for t in pair):
            raise ValueError('human absence requires integer start/end ticks')
        start,end=pair
        if not 0<=start<end<=max_steps: raise ValueError('human absence outside episode')
        if windows and start<=windows[-1][1]: raise ValueError('human absences must be sorted, non-overlapping and non-adjacent')
        windows.append((start,end))
    return tuple(windows)


class ScenarioRuntime:
    def __init__(self, *, absences, fault, seed):
        self.absences=absences; self.fault=fault; self.rng=KeyedRNG(seed)
        self.present=True; self.events=[]; self.private_draws=[]
        self._deferred=None;self._fault_attempt=None;self._activated=set();self._applied_ticks={}

    def _event(self,tick,kind,**details):
        self.events.append({'tick':tick,'kind':kind,**details})

    def window(self,tick):
        return next((pair for pair in self.absences if pair[0]<=tick<pair[1]),None)

    def update_attendance(self, tick, *, human_busy):
        """Return true on an actual admission-availability transition."""
        window=self.window(tick)
        if window is not None and human_busy:
            if self._deferred!=window:
                self._event(tick,'absence_deferred_for_active_work',start_tick=window[0],end_tick=window[1]);self._deferred=window
            return False
        wanted=window is None
        if wanted!=self.present:
            self.present=wanted
            self._event(tick,'human_available' if wanted else 'human_unavailable')
            self._deferred=None
            return True
        return False

    def waiting_for_return(self,tick):
        return not self.present and self.window(tick) is not None

    def assign_robot(self,attempt):
        # Keying by task-local attempt, not global call/order or policy run seed.
        self._fault_attempt=None
        s=self.fault
        if s is None or attempt.task_id not in s.tasks or attempt.number not in s.attempts:return
        draw=self.rng.stream('grasp-actuator-fault-v1',attempt.task_id,attempt.executor_id,attempt.number).random()
        selected=draw<s.probability
        self.private_draws.append({'attempt_id':attempt.id,'draw':draw,'probability':s.probability,'selected':selected})
        if selected:self._fault_attempt=attempt.id

    def apply_prepared_gripper_fault(self,backend,attempt,controller):
        if self._fault_attempt!=attempt.id or controller.status.stage!='close': return
        from ..robot.manipulation import PickPlaceController
        if not isinstance(controller,PickPlaceController): raise RuntimeError('unsupported controller for close actuator fault')
        ctrl=backend.data.ctrl.copy()
        requested=float(ctrl[controller.gripper]);applied=float(controller.spec.opening_command)
        ctrl[controller.gripper]=applied
        backend.set_controls(ctrl)
        if attempt.id not in self._activated:
            self._activated.add(attempt.id)
            self._event(backend.tick,'grasp_actuator_fault_started',attempt_id=attempt.id,requested_command=requested,applied_command=applied)
        self._applied_ticks[attempt.id]=self._applied_ticks.get(attempt.id,0)+1

    def finish_robot(self,tick,attempt):
        if attempt.id in self._activated:
            self._event(tick,'grasp_actuator_fault_finished',attempt_id=attempt.id,overridden_physics_ticks=self._applied_ticks[attempt.id])
        if self._fault_attempt==attempt.id: self._fault_attempt=None
