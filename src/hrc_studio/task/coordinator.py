"""Transactional task execution ledger for a single authoritative physics clock."""
from __future__ import annotations
from dataclasses import dataclass, replace
from enum import Enum
from threading import RLock
from types import MappingProxyType
from typing import Iterable, Mapping

from ..core.contracts import ActionCandidate, PhysicsSnapshot, TaskObservation, require_int, require_name
from .graph import AGENTS, TaskGraph
from .verification import verify_placements, safe_rest, PhysicalCheck


class TaskStatus(str, Enum):
    PENDING="pending"
    RUNNING="running"
    RECOVERING="recovering"
    SUCCEEDED="succeeded"
    FAILED="failed"


class TaskConflict(RuntimeError):
    """Attempt cannot be dispatched, completed or released in this state."""


@dataclass(frozen=True, slots=True)
class Attempt:
    id: str
    task_id: str
    executor_id: str
    number: int
    started_tick: int
    status: TaskStatus = TaskStatus.RUNNING
    ended_tick: int | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class AttemptEvent:
    tick: int
    attempt_id: str
    kind: str
    detail: str


@dataclass(frozen=True, slots=True)
class SampleResult:
    attempt: Attempt
    checks: PhysicalCheck
    settled_ns: int
    completed: bool


class TaskCoordinator:
    """Trusted orchestrator, with no authority or allocation policy embedded.

    Capabilities are disabled by default. Enable only executor/task pairs
    that passed the applicable physical manipulation/inspection acceptance
    checks; nominal graph eligibility alone never enables dispatch. Current
    motion/workspace safety checks are independent and must be supplied by
    runtime/controller before actual movement.
    """
    def __init__(self, graph: TaskGraph, *, validated_capabilities=(),
                 timestep_ns: int=2_000_000, verification_ns: int=500_000_000,
                 max_attempts: int=3, episode_limit_ns: int=600_000_000_000):
        if not isinstance(graph,TaskGraph):
            raise ValueError("TaskGraph required")
        for name,value in (("timestep_ns",timestep_ns),("verification_ns",verification_ns),
                           ("max_attempts",max_attempts),("episode_limit_ns",episode_limit_ns)):
            require_int(value,name,minimum=1)
        self.graph=graph
        self.timestep_ns=timestep_ns
        self.verification_ns=verification_ns
        self.max_attempts=max_attempts
        self.episode_limit_ns=episode_limit_ns
        self._lock=RLock()
        self._clock_tick=-1
        self._status={task.id:TaskStatus.PENDING for task in graph.tasks}
        self._counts={task.id:0 for task in graph.tasks}
        self._attempts={}
        self._owners={}
        self._busy={}
        self._events=[]
        self._executed=set()
        self._inspected=set()
        self._intermediate_completed=set()
        self._windows={}
        self._capabilities=frozenset()
        self.set_validated_capabilities(validated_capabilities)

    @property
    def statuses(self):
        with self._lock:
            return MappingProxyType(dict(self._status))

    @property
    def reservations(self):
        with self._lock:
            return MappingProxyType(dict(self._owners))

    @property
    def active_agents(self):
        with self._lock:
            return MappingProxyType(dict(self._busy))

    @property
    def attempts(self):
        with self._lock:
            return tuple(self._attempts.values())

    @property
    def events(self):
        with self._lock:
            return tuple(self._events)

    @property
    def complete(self):
        with self._lock:
            return all(status is TaskStatus.SUCCEEDED for status in self._status.values())

    @property
    def terminal(self):
        with self._lock:
            return (not self._busy and all(status in (TaskStatus.SUCCEEDED,TaskStatus.FAILED)
                                          for status in self._status.values())) or (
                        not self._busy and self._clock_tick*self.timestep_ns >= self.episode_limit_ns)

    def set_validated_capabilities(self,pairs):
        """Replace evidence-backed capability allowlist while no agent running."""
        with self._lock:
            if self._busy:
                raise TaskConflict("cannot replace capabilities during active attempts")
            capabilities=frozenset(tuple(pair) for pair in pairs)
            for pair in capabilities:
                if len(pair)!=2 or pair[0] not in self.graph.by_id or pair[1] not in self.graph.by_id[pair[0]].eligible_agents:
                    raise ValueError(f"non-nominal capability {pair}")
            self._capabilities=capabilities

    @staticmethod
    def _held(held_parts):
        if isinstance(held_parts,str):
            raise ValueError("held_parts must be an iterable of body IDs")
        held=frozenset(held_parts)
        for part in held:
            require_name(part,"held part")
        return held

    def _clock(self,snapshot):
        if type(snapshot) is not PhysicsSnapshot:
            raise ValueError("trusted PhysicsSnapshot required")
        if snapshot.time_ns != snapshot.tick*self.timestep_ns:
            raise ValueError("snapshot clock differs from task clock")
        if snapshot.tick < self._clock_tick:
            raise ValueError("stale physics snapshot")
        self._clock_tick=snapshot.tick

    def observations(self):
        with self._lock:
            return tuple(TaskObservation(t.id,self._status[t.id].value,self._counts[t.id]) for t in self.graph.tasks)

    @staticmethod
    def _executor_locks(task,executor):
        """Reserve accountable executor and any process-required participants."""
        return tuple(a for a in AGENTS if a==executor or a in task.required_agents)

    def _reason(self,task_id,agent,snapshot,held,available,runtime_ineligible):
        if task_id not in self.graph.by_id:
            return "unknown task"
        task=self.graph.by_id[task_id]
        if self._status[task_id] is not TaskStatus.PENDING:
            return "task is "+self._status[task_id].value
        if snapshot.time_ns >= self.episode_limit_ns:
            return "episode deadline"
        if agent not in task.eligible_agents:
            return "executor excluded by process rule"
        if (task_id,agent) not in self._capabilities:
            return "physical capability not validated"
        if self._counts[task_id]>=self.max_attempts:
            return "retry budget exhausted"
        if any(a not in available or a in self._busy for a in self._executor_locks(task,agent)):
            return "executor unavailable or busy" if not task.required_agents else "required participant unavailable or busy"
        if any(self._status[dep] is not TaskStatus.SUCCEEDED for dep in task.dependencies):
            return "dependencies incomplete"
        if any(resource in self._owners for resource in task.resources):
            return "exclusive resource reserved"
        if any(part in held for part in task.parts):
            return "part already held"
        if (task_id,agent) in runtime_ineligible:
            return "runtime feasibility: "+str(runtime_ineligible[(task_id,agent)])
        checks=verify_placements(task.required_before,snapshot,held_parts=held)
        if not checks.passed:
            return "physical prerequisite: "+"; ".join(checks.reasons)
        bodies={body.body_id for body in snapshot.body_states}
        if any(part not in bodies for part in task.parts):
            return "physical prerequisite: required part absent"
        if any(not safe_rest(part,snapshot,held_parts=held) for part in task.parts):
            return "physical prerequisite: part not safely resting"
        return None

    def candidates(self,snapshot: PhysicsSnapshot,*,held_parts,
                   available_agents=AGENTS,runtime_ineligible: Mapping|None=None):
        with self._lock:
            self._clock(snapshot)
            held=self._held(held_parts)
            available=frozenset(available_agents)
            rejected=runtime_ineligible or {}
            result=[]
            for task in self.graph.tasks:
                for agent in AGENTS:
                    reason=self._reason(task.id,agent,snapshot,held,available,rejected)
                    result.append(ActionCandidate(f"{task.id}:{agent}","assign",task.id,agent,
                                                  reason is None,reason))
            return tuple(result)

    def dispatch(self,task_id,executor,snapshot:PhysicsSnapshot,*,held_parts,
                 available_agents=AGENTS,runtime_ineligible: Mapping|None=None) -> Attempt:
        """Atomic check + resource and executor reservation, no partial locks."""
        with self._lock:
            self._clock(snapshot)
            held=self._held(held_parts)
            reason=self._reason(task_id,executor,snapshot,held,frozenset(available_agents),runtime_ineligible or {})
            if reason:
                raise TaskConflict(reason)
            task=self.graph.by_id[task_id]
            number=self._counts[task_id]+1
            attempt=Attempt(f"{task_id}:{number}",task_id,executor,number,snapshot.tick)
            for resource in task.resources:
                self._owners[resource]=attempt.id
            for participant in self._executor_locks(task,executor):
                self._busy[participant]=attempt.id
            self._status[task_id]=TaskStatus.RUNNING
            self._counts[task_id]=number
            self._attempts[attempt.id]=attempt
            self._events.append(AttemptEvent(snapshot.tick,attempt.id,"dispatch",executor))
            return attempt

    def _active(self,attempt_id,*,recovering=False):
        attempt=self._attempts.get(attempt_id)
        expected=TaskStatus.RECOVERING if recovering else TaskStatus.RUNNING
        if attempt is None or attempt.status is not expected:
            raise TaskConflict(f"attempt not {expected.value}: {attempt_id}")
        return attempt,self.graph.by_id[attempt.task_id]

    def mark_inspection_done(self,attempt_id,snapshot):
        with self._lock:
            self._clock(snapshot)
            attempt,task=self._active(attempt_id)
            if not task.inspection_required:
                raise TaskConflict("task has no inspection")
            self._inspected.add(attempt_id)
            self._events.append(AttemptEvent(snapshot.tick,attempt.id,"inspection","controller inspection complete"))

    def mark_execution_done(self,attempt_id,snapshot):
        """Trusted controller acknowledgement; never sufficient for credit."""
        with self._lock:
            self._clock(snapshot)
            attempt,task=self._active(attempt_id)
            if task.intermediate and attempt_id not in self._intermediate_completed:
                raise TaskConflict("intermediate verification incomplete")
            if task.inspection_required and attempt_id not in self._inspected:
                raise TaskConflict("inspection acknowledgement missing")
            if attempt_id not in self._executed:
                self._executed.add(attempt_id)
                self._events.append(AttemptEvent(snapshot.tick,attempt.id,"execution_done","controller acknowledged"))

    def _window(self,key,snapshot,passed):
        """Gap or failed sample resets dwell; same-tick cannot increase it."""
        previous=self._windows.get(key)
        if not passed:
            self._windows.pop(key,None)
            return 0
        if previous is None or snapshot.tick>previous[0]+1:
            self._windows[key]=(snapshot.tick,snapshot.time_ns)
            return 0
        if snapshot.tick<previous[0]:
            raise ValueError("out-of-order verification sample")
        self._windows[key]=(snapshot.tick,previous[1])
        return snapshot.time_ns-previous[1]

    def sample_intermediate(self,attempt_id,snapshot,*,held_parts):
        with self._lock:
            self._clock(snapshot)
            attempt,task=self._active(attempt_id)
            if not task.intermediate:
                raise TaskConflict("task has no intermediate gate")
            if snapshot.time_ns>=self.episode_limit_ns:
                failed=self.fail(attempt_id,snapshot,"episode deadline")
                return SampleResult(failed,PhysicalCheck(False,("episode deadline",)),0,False)
            checks=verify_placements(task.intermediate,snapshot,held_parts=self._held(held_parts))
            dwell=self._window((attempt_id,"intermediate"),snapshot,checks.passed)
            if dwell>=self.verification_ns and attempt_id not in self._intermediate_completed:
                self._intermediate_completed.add(attempt_id)
                self._events.append(AttemptEvent(snapshot.tick,attempt_id,"intermediate_verified","inserts seated, cover staged"))
            return SampleResult(attempt,checks,dwell,attempt_id in self._intermediate_completed)

    def sample(self,attempt_id,snapshot,*,held_parts):
        with self._lock:
            self._clock(snapshot)
            attempt,task=self._active(attempt_id)
            if snapshot.time_ns>=self.episode_limit_ns:
                failed=self.fail(attempt_id,snapshot,"episode deadline")
                return SampleResult(failed,PhysicalCheck(False,("episode deadline",)),0,False)
            checks=verify_placements(task.completion,snapshot,held_parts=self._held(held_parts))
            reasons=list(checks.reasons)
            if attempt_id not in self._executed:
                reasons.append("controller execution acknowledgement missing")
            checked=PhysicalCheck(not reasons,tuple(reasons))
            dwell=self._window((attempt_id,"final"),snapshot,checked.passed)
            if dwell>=self.verification_ns:
                attempt=replace(attempt,status=TaskStatus.SUCCEEDED,ended_tick=snapshot.tick)
                self._attempts[attempt_id]=attempt
                self._status[task.id]=TaskStatus.SUCCEEDED
                self._release(attempt,task)
                self._events.append(AttemptEvent(snapshot.tick,attempt_id,"verified_success","continuous physical postconditions"))
            return SampleResult(attempt,checked,dwell,attempt.status is TaskStatus.SUCCEEDED)

    def _release(self,attempt,task):
        for resource in task.resources:
            if self._owners.get(resource)!=attempt.id:
                raise RuntimeError("reservation invariant violated")
        participants=self._executor_locks(task,attempt.executor_id)
        if any(self._busy.get(a)!=attempt.id for a in participants):
            raise RuntimeError("executor reservation invariant violated")
        for resource in task.resources:
            del self._owners[resource]
        for participant in participants:
            del self._busy[participant]

    def fail(self,attempt_id,snapshot,reason):
        """Failure/cancellation retains reservations until trusted recovery."""
        with self._lock:
            require_name(reason,"failure reason")
            self._clock(snapshot)
            attempt,task=self._active(attempt_id)
            failed=replace(attempt,status=TaskStatus.RECOVERING,reason=reason)
            self._attempts[attempt_id]=failed
            self._status[task.id]=TaskStatus.RECOVERING
            self._events.append(AttemptEvent(snapshot.tick,attempt_id,"recovery_required",reason))
            return failed

    def confirm_safe_release(self,attempt_id,snapshot,*,held_parts,controllers_safe:bool):
        """Release only once controller confirms safe state and all parts rest."""
        with self._lock:
            self._clock(snapshot)
            attempt,task=self._active(attempt_id,recovering=True)
            held=self._held(held_parts)
            if controllers_safe is not True or not all(safe_rest(p,snapshot,held_parts=held) for p in task.parts):
                raise TaskConflict("unsafe recovery: controller/part state not released and stable")
            self._release(attempt,task)
            failed=replace(attempt,status=TaskStatus.FAILED,ended_tick=snapshot.tick)
            self._attempts[attempt_id]=failed
            terminal=self._counts[task.id]>=self.max_attempts or snapshot.time_ns>=self.episode_limit_ns
            self._status[task.id]=TaskStatus.FAILED if terminal else TaskStatus.PENDING
            self._events.append(AttemptEvent(snapshot.tick,attempt_id,"failure_released",attempt.reason or "failure"))
            # Descendants of a permanently failed prerequisite cannot run.
            for task_id in self.graph.topological_ids:
                descendant=self.graph.by_id[task_id]
                if self._status[task_id] is TaskStatus.PENDING and any(self._status[d] is TaskStatus.FAILED for d in descendant.dependencies):
                    self._status[task_id]=TaskStatus.FAILED
                    self._events.append(AttemptEvent(snapshot.tick,attempt_id,"dependency_failed",task_id))
            return failed

    def expire(self,snapshot):
        """At episode limit, mark pending tasks failed; active tasks recover."""
        with self._lock:
            self._clock(snapshot)
            if snapshot.time_ns<self.episode_limit_ns:
                return
            for task_id,status in tuple(self._status.items()):
                if status is TaskStatus.PENDING:
                    self._status[task_id]=TaskStatus.FAILED
            for attempt_id in dict.fromkeys(self._busy.values()):
                if self._attempts[attempt_id].status is TaskStatus.RUNNING:
                    self.fail(attempt_id,snapshot,"episode deadline")

