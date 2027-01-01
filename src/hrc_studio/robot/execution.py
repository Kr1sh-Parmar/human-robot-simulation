"""Task-level Panda execution profiles using an explicit shared hardware clock.

An A5 attempt reserves both inserts in the trusted scheduler; this controller
never awards task credit. Each constituent transfer must be physically valid,
and completion additionally requires the entire A5 graph postcondition. No
physical state is assigned in this module.
"""
from __future__ import annotations

from dataclasses import replace
import math
import numpy as np

from ..core.contracts import PhysicsSnapshot
from ..task.coordinator import SampleResult, TaskStatus
from ..task.graph import BASE_PARTS, COVER_STAGE, I1_STAGE, I2_STAGE, I1, I2, COVER_FINAL, FULL_ASSEMBLY
from ..task.verification import verify_placements
from .manipulation import (ManipulationStatus, PickPlaceController, PickPlaceSpec,
                           StageEvent, robot_task_spec)
from .motion import JointCollisionChecker, LOW, HIGH
from .panda import PandaNativeModel


def insert_staging_spec(part: str) -> PickPlaceSpec:
    if part not in ("insert_1", "insert_2"):
        raise ValueError(f"Unknown staging insert {part}")
    return PickPlaceSpec(object_name=part, grasp_site="grasp_"+part,
                         source_support="part_tray", destination_site="target_"+part+"_stage",
                         destination_support="cover_jig", pose_tolerance_m=.005,
                         grasp_tcp_z_offset_m=.012)


class InsertStagingController:
    """Two sequential physical transfers for A5, with retained child custody.

    Both resources remain reserved until the scheduler independently verifies
    the whole operation. If a previous attempt staged the first insert before
    failing, an independently verified staged prefix may be reused, but it
    receives no additional lift/transfer event. Any failure aborts the composite
    attempt and preserves custody from the current child.
    """
    targets = (I1_STAGE, I2_STAGE)

    def __init__(self, backend, *, seed: int = 11):
        self.backend = backend
        self.seed = int(seed)
        self._index = 0
        self._state = "running"
        self._reason = ""
        self._child: PickPlaceController | None = None
        self._speed_factor = 1.
        self._expected_tick = backend.tick
        self._prepared = False
        self._last: ManipulationStatus | None = None
        self.events = [StageEvent(backend.tick, "ready", "A5 composite operation started")]
        self.component_results: list[ManipulationStatus] = []

    @property
    def held_parts(self) -> tuple[str, ...]:
        return self._child.held_parts if self._child is not None else ()

    @property
    def status(self) -> ManipulationStatus:
        if self._child is not None:
            child = self._child.status
            part = self.targets[self._index].part
            return replace(child, state=self._state, stage=f"{part}:{child.stage}",
                           reason=self._reason or child.reason)
        if self._last is not None:
            return replace(self._last, state=self._state, tick=self.backend.tick,
                           stage="between_transfers" if self._state == "running" else "settle",
                           reason=self._reason)
        return ManipulationStatus(self._state, "ready", self.backend.tick, self._reason,
                                  0., 0., 0., 0., 0., 0)

    def set_speed_factor(self, factor: float) -> None:
        if type(factor) not in (int, float) or not math.isfinite(factor) or not 0 < factor <= 1.:
            raise ValueError("Robot arm speed factor must be in (0,1]")
        if self._prepared:
            raise RuntimeError("Cannot change speed factor during a prepared tick")
        self._speed_factor = float(factor)
        if self._child is not None and not self._child.status.terminal:
            self._child.set_speed_factor(factor)

    def _terminate(self, state, reason):
        if self._child is not None and state != "completed" and not self._child.status.terminal:
            self._child.cancel()
        self._prepared = False
        self._state = state
        self._reason = reason
        self.events.append(StageEvent(self.backend.tick, state, reason))
        return self.status

    def cancel(self):
        if self._state == "running":
            return self._terminate("cancelled", "Stop/position hold; child custody preserved")
        return self.status

    def _verify(self, targets):
        return verify_placements(tuple(targets), self.backend.snapshot(),
                                 held_parts=frozenset(self.held_parts))

    def _begin_next(self):
        # Prerequisite cover and completed/reused prefix must still satisfy the
        # physical postcondition at each sub-operation boundary.
        checked = self._verify((COVER_STAGE, *self.targets[:self._index]))
        if not checked.passed:
            self._terminate("failed", "Invalid A5 prerequisite/prefix: " + "; ".join(checked.reasons))
            return
        while self._index < len(self.targets):
            target = self.targets[self._index]
            if not self._verify((target,)).passed:
                self._child = PickPlaceController(self.backend, insert_staging_spec(target.part), seed=self.seed)
                self._child.set_speed_factor(self._speed_factor)
                self.events.append(StageEvent(self.backend.tick, target.part, "Started physical constituent transfer"))
                return
            self.events.append(StageEvent(self.backend.tick, target.part, "Reused already verified staging pose; no transfer credited"))
            self._index += 1
        final = self._verify((COVER_STAGE, *self.targets))
        if final.passed:
            self._terminate("completed", "All A5 physical staging predicates verified")
        else:
            self._terminate("failed", "A5 final verification failed: " + "; ".join(final.reasons))

    def prepare_tick(self) -> bool:
        if self._state != "running":
            return False
        if self._prepared:
            raise RuntimeError("Composite tick already prepared")
        if self.backend.tick != self._expected_tick:
            self._terminate("failed", "Physics advanced outside composite controller")
            return False
        if self._child is None:
            self._begin_next()
        if self._state != "running":
            return False
        if self._child.prepare_tick():
            self._prepared = True
            return True
        self._consume_result()
        return False

    def _consume_result(self):
        child = self._child
        status = child.status
        if status.state == "completed":
            self.component_results.append(status)
            checked = self._verify((COVER_STAGE, *self.targets[:self._index+1]))
            if not checked.passed:
                return self._terminate("failed", "A5 component/prefix verification failed: " + "; ".join(checked.reasons))
            self.events.append(StageEvent(self.backend.tick, self.targets[self._index].part, "Physical constituent transfer verified"))
            self._last = status
            self._child = None
            self._index += 1
            if self._index == len(self.targets):
                return self._terminate("completed", "All A5 physical staging predicates verified")
        elif status.terminal:
            self.component_results.append(status)
            return self._terminate("failed", f"{self.targets[self._index].part}: {status.reason}")
        return self.status

    def finish_tick(self):
        if not self._prepared:
            raise RuntimeError("No composite tick prepared")
        self._prepared = False
        if self.backend.tick != self._expected_tick + 1:
            return self._terminate("failed", "Expected exactly one shared physics tick")
        self._expected_tick = self.backend.tick
        self._child.finish_tick()
        return self._consume_result()

    def step(self):
        if self.prepare_tick():
            self.backend.step()
            return self.finish_tick()
        return self.status


def final_assembly_spec(part: str) -> PickPlaceSpec:
    """Native tested A7 profiles; narrower approach jaws prevent insert clashes."""
    if part in ("insert_1", "insert_2"):
        return PickPlaceSpec(part, "grasp_"+part, "cover_jig", "target_"+part, "base",
                             yaw_rad=math.pi/2, pose_tolerance_m=.004,
                             grasp_tcp_z_offset_m=.012,
                             opening_command=160. if part=="insert_1" else 130.)
    if part=="cover":
        return PickPlaceSpec("cover", "grasp_cover", "cover_jig", "target_cover_final", "base",
                             destination_contact_supports=("left_block", "right_block"))
    raise ValueError(f"Unknown final assembly component {part}")


class FinalAssemblyController(InsertStagingController):
    """A7 moves two inserts, waits for the independent task gate, then fits cover.

    The sole physics clock remains scheduler-owned. Neither successful child
    motion nor the local placement predicate can authorize the cover transfer:
    the trusted scheduler must provide its independently verified dwell result.
    No partially executed A7 retry is assumed safe; its original prerequisites
    must be restored before a fresh attempt can start.
    """
    targets = (I1, I2, COVER_FINAL)
    required_before = (*BASE_PARTS, COVER_STAGE, I1_STAGE, I2_STAGE)
    intermediate = (*BASE_PARTS, COVER_STAGE, I1, I2)
    minimum_gate_ns = 500_000_000
    gate_timeout_ns = 5_000_000_000

    def __init__(self, backend, *, seed: int = 11, attempt_id: str | None = None):
        super().__init__(backend, seed=seed)
        self.attempt_id = attempt_id
        self.events = [StageEvent(backend.tick, "ready", "A7 composite operation started")]
        self._gate_start_tick: int | None = None
        self._gate_ack = False
        self._gate_hold_q = None
        self._gate_checker = None
        self._gate_robot = None
        self._prepared_gate = False

    @property
    def awaiting_intermediate(self) -> bool:
        return self._state == "running" and self._index == 2 and not self._gate_ack

    @property
    def status(self):
        current=super().status
        if self.awaiting_intermediate:
            return replace(current, stage="intermediate_hold", reason="Awaiting independent scheduler verification")
        return current

    def _enter_gate(self):
        self._gate_start_tick = self.backend.tick
        self._gate_robot = PandaNativeModel(self.backend.model, prefix="panda_")
        self._gate_hold_q = self.backend.data.qpos[list(self._gate_robot.arm_qpos_indices)].copy()
        self._gate_checker = JointCollisionChecker(self.backend, prefix="panda_", penetration_tolerance_m=1e-5)
        self.events.append(StageEvent(self.backend.tick, "intermediate_hold", "Both insert transfers verified; cover prohibited until task-gate acknowledgement"))

    def _gate_valid(self):
        if self.held_parts:
            return False
        return self._verify(self.intermediate).passed

    def _prepare_gate(self):
        if (self.backend.tick-self._gate_start_tick)*self.backend.dt_ns >= self.gate_timeout_ns:
            self._terminate("failed", "Independent intermediate verification timeout")
            return False
        if not self._gate_valid():
            self._terminate("failed", "Intermediate physical predicate lost during hold")
            return False
        # Match the native actuator hold servo. Keep the insert-2 jaw opening
        # (not a new gripper action) while the scheduler observes the dwell.
        robot=self._gate_robot
        data,model=self.backend.data,self.backend.model
        act=list(robot.arm_actuator_ids)
        dofs=list(robot.arm_dof_indices)
        ctrl=data.ctrl.copy()
        torque=data.qfrc_bias[dofs]-data.qfrc_passive[dofs]
        ctrl[act]=np.clip(self._gate_hold_q+torque/model.actuator_gainprm[act,0],LOW,HIGH)
        self.backend.set_controls(ctrl)
        self._prepared=True
        self._prepared_gate=True
        return True

    def acknowledge_intermediate(self, result: SampleResult, *, snapshot: PhysicsSnapshot) -> None:
        """Accept the trusted coordinator's completed, current, independent gate.

        SampleResult itself has no sample-tick field, so the scheduler supplies
        the exact snapshot used by sample_intermediate in the same tick. This
        is a trusted runtime interface, not authorization from a model/policy.
        """
        if not self.awaiting_intermediate or self._prepared:
            raise RuntimeError("A7 is not waiting at an unprepared intermediate gate")
        if (type(snapshot) is not PhysicsSnapshot or snapshot.tick!=self.backend.tick
                or snapshot.time_ns!=self.backend.tick*self.backend.dt_ns):
            raise ValueError("Current scheduler snapshot required for A7 intermediate acknowledgement")
        if (type(result) is not SampleResult or not result.completed or not result.checks.passed
                or result.settled_ns<self.minimum_gate_ns or result.attempt.task_id!="A7"
                or result.attempt.executor_id!="robot" or result.attempt.status is not TaskStatus.RUNNING
                or (self.attempt_id is not None and result.attempt.id!=self.attempt_id)
                or result.attempt.started_tick>self._gate_start_tick
                or (self.backend.tick-self._gate_start_tick)*self.backend.dt_ns<self.minimum_gate_ns
                or not self._gate_valid()):
            raise ValueError("A7 intermediate verification not complete or not valid for this attempt")
        if not verify_placements(self.intermediate,snapshot,held_parts=frozenset()).passed:
            raise ValueError("A7 acknowledgement snapshot does not verify intermediate assembly")
        self._gate_ack=True
        self.events.append(StageEvent(self.backend.tick,"intermediate_acknowledged",f"Coordinator dwell {result.settled_ns} ns verified; cover transfer authorized"))

    def _begin_next(self):
        required=(self.required_before if self._index==0 else
                  (*BASE_PARTS,COVER_STAGE,I1,I2_STAGE) if self._index==1 else self.intermediate)
        checked=self._verify(required)
        if not checked.passed:
            self._terminate("failed", "Invalid A7 prerequisite/prefix: "+"; ".join(checked.reasons))
            return
        if self._index==2 and not self._gate_ack:
            self._terminate("failed", "A7 cover transfer attempted before intermediate acknowledgement")
            return
        target=self.targets[self._index]
        self._child=PickPlaceController(self.backend,final_assembly_spec(target.part),seed=self.seed)
        self._child.set_speed_factor(self._speed_factor)
        self.events.append(StageEvent(self.backend.tick,target.part,"Started A7 physical constituent transfer"))

    def _consume_result(self):
        child=self._child
        status=child.status
        if status.state=="completed":
            self.component_results.append(status)
            expected=((*BASE_PARTS,COVER_STAGE,I1,I2_STAGE) if self._index==0 else
                      self.intermediate if self._index==1 else FULL_ASSEMBLY)
            checked=self._verify(expected)
            if not checked.passed:
                return self._terminate("failed", "A7 component/prefix verification failed: "+"; ".join(checked.reasons))
            self.events.append(StageEvent(self.backend.tick,self.targets[self._index].part,"Physical constituent transfer verified"))
            self._last=status
            self._child=None
            self._index+=1
            if self._index==2:
                self._enter_gate()
            elif self._index==3:
                return self._terminate("completed","Full A7 physical assembly predicates verified")
        elif status.terminal:
            self.component_results.append(status)
            return self._terminate("failed",f"{self.targets[self._index].part}: {status.reason}")
        return self.status

    def prepare_tick(self) -> bool:
        if not self.awaiting_intermediate:
            return super().prepare_tick()
        if self._prepared:
            raise RuntimeError("Composite tick already prepared")
        if self.backend.tick!=self._expected_tick:
            self._terminate("failed","Physics advanced outside A7 intermediate hold")
            return False
        return self._prepare_gate()

    def finish_tick(self):
        if not self._prepared_gate:
            return super().finish_tick()
        if not self._prepared:
            raise RuntimeError("No intermediate hold tick prepared")
        self._prepared=False
        self._prepared_gate=False
        if self.backend.tick!=self._expected_tick+1:
            return self._terminate("failed","Expected exactly one shared physics tick during A7 hold")
        self._expected_tick=self.backend.tick
        q=self.backend.data.qpos[list(self._gate_robot.arm_qpos_indices)]
        if (self._gate_checker.check_live() or np.any(q<LOW-1e-5) or np.any(q>HIGH+1e-5)
                or np.max(np.abs(q-self._gate_hold_q))>.02):
            return self._terminate("failed","Unexpected contact, limit or drift during A7 intermediate hold")
        if not self._gate_valid():
            return self._terminate("failed","Intermediate physical predicate lost during A7 hold")
        return self.status

    def _terminate(self, state, reason):
        self._prepared_gate=False
        return super()._terminate(state,reason)


def robot_task_controller(backend, task_id: str, *, seed: int = 11, attempt_id: str | None = None):
    """Dispatch the named task to a physically tested recipe, not a fallback."""
    if task_id == "A5":
        return InsertStagingController(backend, seed=seed)
    if task_id == "A7":
        return FinalAssemblyController(backend, seed=seed, attempt_id=attempt_id)
    return PickPlaceController(backend, robot_task_spec(task_id), seed=seed)
