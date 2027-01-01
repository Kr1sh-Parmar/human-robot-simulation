"""Native, sequential support-mediated human-to-robot handover benchmark.

The handover is *not* direct hand-to-gripper transfer. One named part and its
reservation persist across donor release, an independently sampled support dwell,
and recipient contact grasp. The ordinary assembly presets are unaffected.
The trusted caller alone advances the authoritative physics clock.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from .graph import BASE, LEFT
from .verification import Placement, verify_placement, verify_placements
from .workspace import is_human_parked
from .safety import SafetySupervisor
from ..human.execution import HumanTaskController
from ..robot.manipulation import PickPlaceController, robot_task_spec
from ..robot.parking import is_robot_parked


SOURCE_LEFT = Placement("left_block", "part_tray", (-.055,-.09,.025),
                        ("part_tray",), position_tolerance_m=.005)
STAGED_LEFT = Placement("left_block", "transfer_pad", (0., 0., .025),
                        ("transfer_pad",), position_tolerance_m=.005)


@dataclass(frozen=True, slots=True)
class HandoverEvent:
    tick: int
    phase: str
    custody: str
    reason: str


@dataclass(frozen=True, slots=True)
class HandoverStatus:
    state: str
    stage: str
    reason: str
    tick: int
    held_parts: tuple[str, ...]
    custody: str
    transfer_phase: str
    minimum_clearance_m: float
    recipient_result: object = None

    @property
    def terminal(self): return self.state != "running"


class _Donor(HumanTaskController):
    """Existing actual grasp/move/release primitives, with a distinct target."""
    def __init__(self, backend, motion=None):
        super().__init__(backend, "A3", motion=motion)

    def _execute(self):
        yield from self._ready()
        grasp = self.motion.grasp_target("left_block")
        target = self._site("target_transfer_left_block")
        yield from self._move([grasp[0],grasp[1],1.13],"approach")
        yield from self._move(grasp,"descend")
        self._grasp("left_block")
        yield from self._wait(25,"secure_grasp")
        yield from self._transport([grasp[0],grasp[1],1.08],"lift")
        yield from self._transport(target+[0.,0.,.15],"carry")
        yield from self._transport(target+[0.,0.,.002],"lower")
        self._release()
        yield from self._move(target+[0.,0.,.20],"retreat")
        yield from self._park()


class StagedHandover:
    """Trusted recipe for one donor/support/recipient sequence.

    No release of the reservation on failure/cancellation: the supervising
    coordinator must prove safe rest (or explicit recovery) separately. The
    controller does not award A3 graph task credit.
    """
    dwell_ns = 500_000_000
    max_ns = 100_000_000_000

    def __init__(self, backend, *, seed=42, motion=None, supervisor=None, allow_staged_resume=False):
        self.backend=backend
        self.seed=seed
        if supervisor is not None and supervisor.backend is not backend:
            raise ValueError("supervisor must own the handover backend")
        if type(allow_staged_resume) is not bool:
            raise ValueError("allow_staged_resume must be boolean")
        self.monitor=supervisor if supervisor is not None else SafetySupervisor(backend)
        self._speed_factor=1.
        self._expected=backend.tick
        self._start=backend.tick
        self._prepared=False
        self._phase="donor"
        self.state="running"
        self.reason=""
        self._child=None
        self._stable_start=None
        self._custody="source_reserved"
        self.reserved=True
        self.min_distance_m=.25
        self.events=[]
        self.robot_result=None
        if not (is_robot_parked(backend) and is_human_parked(backend)):
            self._stop("failed","Initial robot and human park proof required")
            return
        if not verify_placement(BASE,backend.snapshot(),held_parts=frozenset()).passed:
            self._stop("failed","A3 base prerequisite not physically verified")
            return
        if allow_staged_resume and self._stage_valid():
            self._phase="support_dwell"
            self._custody="released_unverified"
            self._stable_start=self.backend.tick
            self._record("Retry from measured staging pad; restart independent support dwell")
        elif allow_staged_resume and verify_placements((BASE,LEFT),backend.snapshot(),held_parts=frozenset()).passed:
            self._custody="destination_verified"
            self.state="completed"
            self.reason="Retry from verified destination; independent task ledger verification required"
            self._record(self.reason)
        elif verify_placement(SOURCE_LEFT,backend.snapshot(),held_parts=frozenset()).passed:
            self._child=_Donor(backend,motion)
            self._record("donor started; recipient stationary and open")
        else:
            self._stop("failed","Source pose/support/rest not a validated handover starting state")

    @property
    def phase(self): return self._phase

    @property
    def terminal(self): return self.state != "running"

    @property
    def custody(self): return self._custody

    @property
    def held_parts(self): return self._child.held_parts if self._child is not None else ()

    @property
    def status(self):
        child_stage=self._child.status.stage if self._child is not None else self.phase
        return HandoverStatus(self.state,f"{self.phase}:{child_stage}",self.reason,self.backend.tick,
                              self.held_parts,self.custody,self.phase,self.min_distance_m,self.robot_result)

    def set_speed_factor(self,factor):
        if type(factor) not in (int,float) or not math.isfinite(factor) or not 0<factor<=1:
            raise ValueError("handover speed cap requires a finite (0,1] factor")
        self._speed_factor=float(factor)

    def safe_to_release(self):
        """Recovery may release only a terminal empty controller with parked
        donor and a part supported at an already validated source/pad/target.
        An unparked empty recipient can subsequently be parked by the guarded
        scheduler. A donor away from park, doubt about custody/support or a
        protective stop keeps both task owners reserved.
        """
        if not self.terminal or self.held_parts or not is_human_parked(self.backend) or not self.monitor.permit_motion:
            return False
        snapshot=self.backend.snapshot()
        return (verify_placement(BASE,snapshot,held_parts=frozenset()).passed
                and any(verify_placement(p,snapshot,held_parts=frozenset()).passed for p in (SOURCE_LEFT,STAGED_LEFT,LEFT)))

    def _record(self, reason):
        self.events.append(HandoverEvent(self.backend.tick,self.phase,self.custody,reason))

    def _stop(self,state,reason):
        if self._child is not None and not self._child.status.terminal:
            self._child.cancel()
        self.state,self.reason=state,str(reason)
        self._prepared=False
        self._record(self.reason)
        return False

    def cancel(self):
        if not self.terminal:
            self._sync_custody()
            self._stop("cancelled","Supervisor cancelled; reservation retained")

    def _sync_custody(self):
        if self.held_parts and self.phase=="donor": owner="human_grasp"
        elif self.held_parts and self.phase=="recipient": owner="robot_grasp"
        elif self.custody in ("human_grasp","robot_grasp"): owner="released_unverified"
        else: return
        if owner!=self.custody:
            self._custody=owner
            self._record("measured child custody transition")

    def _safety(self,refresh=False):
        reading=self.monitor.observe(refresh_kinematics=refresh)
        if reading.human_robot_distance_m is not None:
            self.min_distance_m=min(self.min_distance_m,reading.human_robot_distance_m)
        if reading.human_robot_distance_m is None or not reading.permit_motion:
            self._sync_custody()
            self._stop("failed","Safety: "+reading.reason)
            return None
        return reading

    def _stage_valid(self):
        return (not self.held_parts and is_human_parked(self.backend)
                and is_robot_parked(self.backend)
                and verify_placements((BASE,STAGED_LEFT),self.backend.snapshot(),held_parts=frozenset()).passed)

    def prepare_tick(self):
        if self.terminal: return False
        if self._prepared: raise RuntimeError("Finish the previous handover tick")
        if self.backend.tick!=self._expected:
            return self._stop("failed","Unexpected external physics tick")
        if (self.backend.tick-self._start)*self.backend.dt_ns > self.max_ns:
            return self._stop("failed","Bounded handover timeout")
        reading=self._safety()
        if reading is None: return False
        if self.phase=="support_dwell":
            if not self._stage_valid():
                return self._stop("failed","Transfer pad pose/support/rest or park proof lost")
            if (self.backend.tick-self._stable_start)*self.backend.dt_ns>=self.dwell_ns:
                self._custody="support_verified"
                self._record("Independent consecutive support dwell proved; donor parked")
                self._phase="recipient"
                self._child=PickPlaceController(self.backend,replace(robot_task_spec("A3"),source_support="transfer_pad"),seed=self.seed)
                self._record("Recipient authorized only after verified donor release")
            else:
                self._prepared=True
                return True
        if self.phase=="donor":
            self._child.motion.set_speed_factor(min(reading.speed_limit_factor,self._speed_factor))
        else:
            self._child.set_speed_factor(min(reading.speed_limit_factor,self._speed_factor))
        prepared=self._child.prepare_tick()
        self._sync_custody()
        if not prepared:
            self._advance()
            return False
        if self._safety(refresh=True) is None: return False
        self._prepared=True
        return True

    def _advance(self):
        if not self._child.status.terminal: return
        if self._child.status.state!="completed":
            self._stop("failed",self._child.status.reason)
            return
        if self.phase=="donor":
            if not self._stage_valid():
                self._stop("failed","Donor finished but staged physical proof invalid")
                return
            self._phase="support_dwell"
            self._custody="released_unverified"
            self._child=None
            self._stable_start=self.backend.tick
            self._record("Donor release and park; start independent support dwell")
        else:
            self.robot_result=self._child.status
            if self.held_parts or not is_human_parked(self.backend) or not verify_placements((BASE,LEFT),self.backend.snapshot(),held_parts=frozenset()).passed:
                self._stop("failed","Recipient final physical placement proof invalid")
                return
            self._custody="destination_verified"
            self.state="completed"
            self.reason="Staged human-to-robot transfer complete; independent task ledger verification still required"
            self._record(self.reason)

    def finish_tick(self):
        if not self._prepared: raise RuntimeError("No prepared handover tick")
        self._prepared=False
        if self.backend.tick!=self._expected+1:
            self._stop("failed","Expected exactly one authoritative physics tick")
            return
        self._expected=self.backend.tick
        if self._child is not None:
            self._child.finish_tick()
            self._sync_custody()
        if self._safety() is None: return
        if self._child is not None: self._advance()
        elif not self._stage_valid(): self._stop("failed","Support/park proof lost during dwell")
