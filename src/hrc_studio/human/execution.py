"""Cooperative, shared-clock human task execution.

Only the scheduler may advance native physics.  The human commands the tested
synthetic articulated surrogate; grasping uses explicitly ideal native welds.
Task completion remains subject to the separate TaskCoordinator predicates.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import mujoco as mj

from .motion import HumanMotion
from ..task.graph import TAB1, TAB2
from ..task.verification import verify_placement


@dataclass(frozen=True, slots=True)
class HumanExecutionStatus:
    state: str
    stage: str
    reason: str
    tick: int
    held_parts: tuple[str, ...]

    @property
    def terminal(self):
        return self.state in {"completed", "failed", "cancelled"}


class _MotionFailure(RuntimeError):
    pass


class HumanTaskController:
    """Execute one human operation while a supervisor owns every physics tick.

    prepare_tick writes at most the next human command and requests one tick;
    finish_tick validates the exact clock advance and actual contact state.
    It is safe to stop without releasing a currently held object. Callers must
    preserve its resource reservations until a trusted recovery verifies rest.
    """

    supported_tasks = ("A1", "A3", "A4", "A6")

    def __init__(self, backend, task_id: str, motion: HumanMotion | None = None):
        if task_id not in self.supported_tasks:
            raise ValueError(f"No tested human execution recipe for {task_id}")
        self.backend = backend
        self.motion = motion or HumanMotion(backend)
        if self.motion.backend is not backend:
            raise ValueError("Human controller and motion must share the backend")
        if self.motion.held_parts:
            raise ValueError("Cannot dispatch a new task while the hand is occupied")
        self.task_id = task_id
        self._state = "running"
        self._stage = "ready"
        self._reason = ""
        self._pending_tick = None
        self._expected_tick = backend.tick
        self._generator = self._execute()

    @property
    def held_parts(self):
        return self.motion.held_parts

    @property
    def status(self):
        return HumanExecutionStatus(self._state,self._stage,self._reason,
                                    self.backend.tick,self.held_parts)

    def _fail(self, reason):
        self._state, self._reason = "failed", reason
        self._pending_tick = None
        self._generator.close()
        return self.status

    def cancel(self, reason="Cancelled by supervisor; human grip retained"):
        if self._state == "running":
            self._state,self._reason = "cancelled", str(reason)
            self._pending_tick = None
            self._generator.close()
        return self.status

    def prepare_tick(self):
        if self.status.terminal:
            return False
        if self._pending_tick is not None:
            raise RuntimeError("finish_tick is required before another command")
        if self.backend.tick != self._expected_tick:
            self._fail("Physics advanced outside human controller")
            return False
        if self.motion._runtime_collision():
            self._fail("Unexpected human contact")
            return False
        try:
            next(self._generator)
        except StopIteration:
            self._state, self._reason = "completed", "Human command sequence complete; physical verification required"
            return False
        except _MotionFailure as exc:
            self._fail(str(exc))
            return False
        self._pending_tick = self.backend.tick+1
        return True

    def finish_tick(self):
        if self._pending_tick is None:
            if self.status.terminal:
                return self.status
            raise RuntimeError("prepare_tick is required before finish_tick")
        if self.backend.tick != self._pending_tick:
            return self._fail("Expected exactly one authoritative physics tick")
        self._expected_tick = self.backend.tick
        self._pending_tick = None
        if self.motion._runtime_collision():
            return self._fail("Unexpected human contact")
        return self.status

    prepare = prepare_tick
    post_step = finish_tick

    def _wait(self, ticks, stage):
        self._stage = stage
        for _ in range(ticks):
            yield None

    def _move(self, target, stage):
        self._stage = stage
        result = yield from self.motion.iter_move_to(target,shared_clock=True)
        if not result.success:
            raise _MotionFailure(f"{stage}: {result.reason}")

    def _transport(self, target, stage):
        self._stage = stage
        result = yield from self.motion.iter_transport(target,shared_clock=True)
        if not result.success:
            raise _MotionFailure(f"{stage}: {result.reason}")

    def _site(self, name):
        i=mj.mj_name2id(self.backend.model,mj.mjtObj.mjOBJ_SITE,name)
        if i<0:
            raise _MotionFailure(f"Missing scene site {name}")
        return np.array(self.backend.data.site_xpos[i],copy=True)

    def _grasp(self,part):
        self._stage="grasp"
        result=self.motion.grasp(part)
        if not result.success:
            raise _MotionFailure(f"grasp: {result.reason}")

    def _release(self):
        self._stage="release"
        result=self.motion.release()
        if not result.success:
            raise _MotionFailure(f"release: {result.reason}")

    def _ready(self):
        """Approach via the previously tested front-of-table clearance corridor."""
        if self.motion.wrist[2] < .9:
            yield from self._move([.08,-.59,.90],"approach_ready")
        yield from self._move([.08,-.59,1.08],"approach_ready")
        yield from self._move([.08,-.44,1.15],"approach_ready")

    def _park(self):
        # Keep the hand and arm away from the robot working envelope.
        yield from self._move([.08,-.44,1.15],"retreat")
        yield from self._move([.08,-.59,1.08],"park")

    def _seat_tabs(self):
        """Seat both retention tabs with reachable front staging (layout v2).

        A retry may contain one previously seated component. Skip that component
        only after checking actual support, pose, rest and released custody.
        All coordinates are taken from current native part and target transforms.
        """
        for placement in (TAB1, TAB2):
            part = placement.part
            if verify_placement(placement,self.backend.snapshot(),
                                held_parts=frozenset(self.held_parts)).passed:
                continue
            grasp = self.motion.grasp_target(part)
            target = self._site("target_"+part)
            yield from self._move([grasp[0],grasp[1],1.11],part+":approach")
            yield from self._move(grasp,part+":descend")
            self._grasp(part)
            yield from self._wait(25,part+":secure_grasp")
            yield from self._transport([grasp[0],grasp[1],1.035],part+":lift")
            yield from self._transport(target+[0.,0.,.09],part+":carry")
            yield from self._transport(target+[0.,0.,.002],part+":lower")
            self._release()
            yield from self._move(target+[0.,0.,.16],part+":retreat")
            yield from self._move([.08,-.44,1.15],part+":clear")
            yield from self._wait(250,part+":settle")
            check = verify_placement(placement,self.backend.snapshot(),
                                     held_parts=frozenset(self.held_parts))
            if not check.passed:
                raise _MotionFailure("; ".join(check.reasons))

    def _execute(self):
        if self.task_id=="A6":
            for placement in (TAB1,TAB2):
                if (not verify_placement(placement,self.backend.snapshot(),
                                         held_parts=frozenset(self.held_parts)).passed
                    and not self.motion.solve(self.motion.grasp_target(placement.part),
                                              collision_check=False).success):
                    raise _MotionFailure(placement.part+": source outside human reach")
        yield from self._ready()
        if self.task_id=="A1":
            yield from self._move([-.24,-.18,1.13],"approach")
            yield from self._move(self.motion.grasp_target("base"),"descend")
            self._grasp("base")
            yield from self._wait(25,"secure_grasp")
            yield from self._transport([-.24,-.18,1.05],"lift")
            yield from self._transport([0.,-.18,1.05],"carry")
            target=self._site("target_base")
            yield from self._transport(target+[0.,0.,.002],"lower")
            self._release()
            yield from self._move([0.,-.18,1.15],"retreat")
        elif self.task_id in ("A3","A4"):
            part="left_block" if self.task_id=="A3" else "right_block"
            grasp=self.motion.grasp_target(part)
            yield from self._move([grasp[0],grasp[1],1.13],"approach")
            yield from self._move(self.motion.grasp_target(part),"descend")
            self._grasp(part)
            yield from self._wait(25,"secure_grasp")
            target=self._site("target_"+part)
            yield from self._transport([grasp[0],grasp[1],1.03 if self.task_id=="A4" else 1.08],"lift")
            # A4 uses a lower transit corridor: the higher A3 trajectory
            # produced retained-block/forearm contact in the real A1-A3-A4 sequence.
            yield from self._transport(target+[0.,0.,.09 if self.task_id=="A4" else .14],"carry")
            yield from self._transport(target+[0.,0.,.002],"lower")
            self._release()
            yield from self._move(target+[0.,0.,.20],"retreat")
        elif self.task_id=="A6":
            yield from self._seat_tabs()
        else:
            raise _MotionFailure("No execution recipe")
        yield from self._park()
        yield from self._wait(250,"settle")



