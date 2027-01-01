"""Shared native physics clock for an explicitly scoped collaboration demo.

The demonstrated capability mask is limited to verified task/executor pairs.
A partial episode must never be reported as a completed assembly.
"""
from __future__ import annotations
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

from .config import ConfigError, ProjectConfig
from .core import AgentObservation, ActionCandidate
from .decision import register_baselines, register_risk_policy, RiskSensitivePolicy
from .decision.authority import AuthorityArbiter, register_authority_policies
from .decision.lookahead import RetryLookaheadPolicy, register_lookahead_policy
from .learning.transfer import register_causal_timing_adjustment, OBSERVATION_REQUIREMENT
from .learning.rl_policy import register_ppo_policy
from .human.behaviour import SyntheticWorkerModel, register_worker_models
from .human.motion import HumanMotion
from .human.execution import HumanTaskController
from .observation import OutcomeReport, OutcomeSensor, SensorConfig, PerformancePrior, BayesianPerformanceEstimator
from .physics import MujocoBackend
from .registry import ModelRegistry
from .robot.manipulation import PickPlaceController
from .task import TaskCoordinator, TaskStatus, TaskConflict, assembly_graph
from .task.scenarios import ScenarioRuntime, GraspFaultSpec, parse_absences, _probability


# Nominal task durations are synthetic initialization values, not measured worker data.
CAPABILITIES = (("A1","human"), ("A2","robot"), ("A3","human"))
NOMINAL = {("A1","human"):20., ("A2","robot"):18., ("A3","human"):14.}
EXPANDED_CAPABILITIES = (("A3","robot"), ("A4","robot"))
EXPANDED_NOMINAL = {("A3","robot"):15., ("A4","robot"):15.}
FINAL_CAPABILITIES = (("A6","human"), ("A7","robot"), ("A8","human"))
FINAL_NOMINAL = {("A6","human"):30., ("A7","robot"):45., ("A8","human"):12.}


class CollaborationSession:
    def __init__(self, config: ProjectConfig):
        if config.backend != "mujoco" or config.scene_id != "assembly_collaboration_demo" or config.timestep_ns != 2_000_000:
            raise ConfigError("collaboration demo requires the 2 ms MuJoCo workcell")
        self.config = config
        parameters = config.scene_parameters
        if set(parameters) - {"parallel","workspace_guarded","expanded_capabilities","human_right_block","insert_staging","full_assembly","physical_intrusion","worker_pacing","tail_overlap","staged_handover","duration_observation_mode","authority_mode","sensor_delay_ticks","interruption_tick","interruption_ticks","human_absences","robot_grasp_fault","sensor_missing_probability","sensor_duration_noise_log_sd","missing_cover"}:
            raise ConfigError("unknown collaboration scene parameter")
        self.parallel = parameters.get("parallel",True)
        self.workspace_guarded = parameters.get("workspace_guarded",False)
        self.expanded = parameters.get("expanded_capabilities",False)
        self.human_right_block = parameters.get("human_right_block",False)
        self.insert_staging = parameters.get("insert_staging",False)
        self.full_assembly = parameters.get("full_assembly",False)
        self.physical_intrusion = parameters.get("physical_intrusion",False)
        self.worker_pacing = parameters.get("worker_pacing",False)
        self.tail_overlap = parameters.get("tail_overlap",False)
        self.staged_handover = parameters.get("staged_handover",False)
        self.mode = parameters.get("authority_mode","adaptive")
        self.duration_mode=parameters.get("duration_observation_mode","all_attempts")
        if self.duration_mode not in ("all_attempts","successful_only"):
            raise ConfigError("invalid duration observation mode")
        self.delay = parameters.get("sensor_delay_ticks",20)
        self.interrupt_at = parameters.get("interruption_tick",None)
        self.interrupt_length = parameters.get("interruption_ticks",100)
        try:
            self.absences=parse_absences(parameters.get("human_absences",[]),config.max_steps)
            fault=parameters.get("robot_grasp_fault")
            self.grasp_fault=GraspFaultSpec.parse(fault) if fault is not None else None
            self.sensor_missing=_probability(parameters.get("sensor_missing_probability",0.),"sensor_missing_probability")
            self.sensor_noise=_probability(parameters.get("sensor_duration_noise_log_sd",0.),"sensor_duration_noise_log_sd",2.)
        except ValueError as exc: raise ConfigError(str(exc)) from exc
        self.missing_cover=parameters.get("missing_cover",False)
        if type(self.missing_cover) is not bool: raise ConfigError("missing_cover requires bool")
        if (self.absences or self.grasp_fault or self.missing_cover) and (not self.workspace_guarded or self.parallel or self.tail_overlap or self.staged_handover):
            raise ConfigError("scenario actors require guarded sequential assembly, without overlap or handover")
        if self.missing_cover and (self.full_assembly or self.physical_intrusion):
            raise ConfigError("missing-cover variant uses the v1 guarded layout")
        if self.grasp_fault and any(t not in (("A2","A3","A4") if self.expanded else ("A2",)) for t in self.grasp_fault.tasks):
            raise ConfigError("robot grasp fault target is not a validated single-part capability")
        if any(type(v) is not bool for v in (self.parallel,self.workspace_guarded,self.expanded,self.human_right_block,self.insert_staging,self.full_assembly,self.physical_intrusion,self.worker_pacing,self.tail_overlap,self.staged_handover)) or self.mode not in ("adaptive","shared","fixed_human","fixed_robot"):
            raise ConfigError("invalid parallel or authority_mode")
        if self.staged_handover and (not self.workspace_guarded or self.parallel or self.expanded or self.human_right_block or self.insert_staging or self.full_assembly or self.physical_intrusion or self.worker_pacing or self.tail_overlap):
            raise ConfigError("staged handover requires guarded sequential three-task v1 transfer workcell")
        if self.tail_overlap and (not self.full_assembly or self.worker_pacing or self.interrupt_at is not None):
            raise ConfigError("tail overlap requires nominal full v2 guarded assembly without worker pacing or external interruption")
        if self.worker_pacing and not self.workspace_guarded:
            raise ConfigError("physical worker pacing requires guarded workspace")
        if self.expanded and not self.workspace_guarded:
            raise ConfigError("expanded manipulation recipes require guarded workspace")
        if self.human_right_block and not self.expanded:
            raise ConfigError("human right-block recipe requires expanded capabilities")
        if self.insert_staging and not self.expanded:
            raise ConfigError("insert staging requires expanded capabilities")
        if self.full_assembly and not (self.workspace_guarded and self.expanded and self.human_right_block and self.insert_staging and not self.parallel):
            raise ConfigError("full assembly requires guarded sequential workspace and all prior capability flags")
        if self.physical_intrusion and (not self.workspace_guarded or self.parallel or self.full_assembly or self.interrupt_at is not None):
            raise ConfigError("physical intrusion requires guarded sequential v1 workspace without external interruption")
        if type(self.delay) is not int or not 0 <= self.delay <= 10000:
            raise ConfigError("invalid sensor delay")
        if self.interrupt_at is not None and (type(self.interrupt_at) is not int or self.interrupt_at < 300):
            raise ConfigError("interruption_tick must be >=300 or null")
        if type(self.interrupt_length) is not int or self.interrupt_length < 1:
            raise ConfigError("interruption_ticks must be positive")
        asset_name="assembly_handover_v1.xml" if self.staged_handover else ("assembly_human_intrusion_v1.xml" if self.physical_intrusion else ("assembly_human_v2.xml" if self.full_assembly else "assembly_human_v1.xml"))
        if self.missing_cover: asset_name="assembly_human_missing_cover_v1.xml"
        asset = Path(__file__).resolve().parents[2] / "assets/workcells" / asset_name
        self.layout_asset=asset.name
        self.backend = MujocoBackend.from_xml_path(asset,reset_keyframe="panda_home")
        self._initialize()

    def _initialize(self):
        from .task.safety import SafetySupervisor
        registry = ModelRegistry()
        register_baselines(registry); register_risk_policy(registry); register_ppo_policy(registry); register_lookahead_policy(registry); register_worker_models(registry); register_authority_policies(registry); register_causal_timing_adjustment(registry)
        specs = dict(self.config.models)
        if set(specs) - {"allocation","human_behaviour","authority","predictor"}:
            raise ConfigError("this demo supports allocation, authority, human_behaviour and predictor model configuration")
        def resolve(role, default):
            if role not in specs:
                return default
            return registry.construct(role,specs[role],available_observations=frozenset())
        self.predictor=registry.construct("predictor",specs["predictor"],available_observations=frozenset({OBSERVATION_REQUIREMENT})) if "predictor" in specs else None
        self.predictor_evidence=None
        self.worker_model = resolve("human_behaviour",SyntheticWorkerModel())
        self.worker = self.worker_model.initialize()
        self.worker_runtime = None
        if self.worker_pacing:
            from .human.physical_behaviour import PhysicalWorkerRuntime
            self.worker_runtime = PhysicalWorkerRuntime(self.worker_model,seed=self.config.seed,dt_ns=self.backend.dt_ns,initial_tick=self.backend.tick)
            self.worker = self.worker_runtime.state
        self.policy = resolve("allocation",RiskSensitivePolicy())
        if isinstance(self.policy,RetryLookaheadPolicy) and self.policy.max_attempts!=2:
            raise ConfigError("retry lookahead requires the coordinator attempt budget of 2")
        if "authority" in specs:
            if "authority_mode" in self.config.scene_parameters:
                raise ConfigError("choose an authority model or scene authority_mode, not both")
            self.arbiter = resolve("authority", None)
            if not isinstance(self.arbiter, AuthorityArbiter):
                raise ConfigError("authority model must support proposal arbitration")
            if "allocation" in specs:
                self.arbiter = replace(self.arbiter, robot_policy=self.policy)
            self.mode = self.arbiter.mode
        else:
            self.arbiter = AuthorityArbiter(mode=self.mode,robot_policy=self.policy)
        self.motion = HumanMotion(self.backend,missing_parts=("cover",) if self.missing_cover else ())
        self.graph = assembly_graph(staged_handover=self.staged_handover)
        self.capabilities=CAPABILITIES+EXPANDED_CAPABILITIES if self.expanded else CAPABILITIES
        nominal={**NOMINAL,**EXPANDED_NOMINAL} if self.expanded else dict(NOMINAL)
        if self.human_right_block:
            self.capabilities+=(("A4","human"),)
            nominal={**nominal,("A4","human"):16.}
        if self.insert_staging:
            self.capabilities+=(("A5","robot"),)
            nominal={**nominal,("A5","robot"):30.}
        if self.full_assembly:
            self.capabilities+=FINAL_CAPABILITIES
            nominal={**nominal,**FINAL_NOMINAL}
        if self.staged_handover:
            self.capabilities=tuple(c for c in self.capabilities if c[0]!="A3")+(("A3","robot"),)
            nominal.pop(("A3","human"))
            nominal[("A3","robot")]=38.  # composite donor + support + recipient, not robot-only time
        self.nominal = dict(nominal)
        self.coordinator = TaskCoordinator(self.graph,validated_capabilities=self.capabilities,
            timestep_ns=self.backend.dt_ns,max_attempts=2,episode_limit_ns=self.config.max_steps*self.backend.dt_ns)
        self.sensor = OutcomeSensor(("human","robot"),self.graph.topological_ids,dt_ns=self.backend.dt_ns,
            seed=self.config.seed,config=SensorConfig(delay_ticks=self.delay,missing_probability=self.sensor_missing,duration_noise_log_sd=self.sensor_noise))
        self.estimator = BayesianPerformanceEstimator(
            (PerformancePrior(agent,task,seconds) for (task,agent),seconds in nominal.items()), duration_mode=self.duration_mode)
        self.safety = SafetySupervisor(self.backend)
        self.intrusion=None
        if self.physical_intrusion:
            from .task.intrusion import ObstacleIntrusion
            self.intrusion=ObstacleIntrusion(self.backend)
        self.parking = None
        self.workspace_events = []
        self.workspace_mask = {}
        self._tail_admitted = False
        self._tail_fault = False
        self.minimum_clearance_m = None
        self.minimum_obstacle_clearance_m = None
        self.park_ticks = 0
        if self.workspace_guarded:
            from .task.workspace import WorkspaceAdmissionPlanner
            self.workspace = WorkspaceAdmissionPlanner(self.graph)
        else:
            self.workspace = None
        self.active = {}
        self.leader = "human"
        self.decisions = []
        self.outcomes = []
        self.execution_trace = []
        self.belief = None
        self.overlap_ticks = 0
        self._last_dispatch_check = -100
        self._last_progress = self.tick
        self._completion = ""
        self._interruption = False
        self._used_interruption = False
        self._manual_stop = None
        self._manual_stop_used = False
        self.scenario=ScenarioRuntime(absences=self.absences,fault=self.grasp_fault,seed=self.config.seed)
        self.scenario.update_attendance(self.tick,human_busy=False)
        if self.missing_cover:self.scenario._event(self.tick,"missing_inventory",part="cover",source="authored native asset")

    @property
    def tick(self): return self.backend.tick
    @property
    def time_s(self): return self.tick*self.backend.dt_ns/1e9
    @property
    def completion_reason(self): return self._completion
    @property
    def finished(self): return bool(self._completion)

    def _held(self):
        held = set(self.motion.held_parts)
        if "robot" in self.active:
            controller = self.active["robot"]["controller"]
            if hasattr(controller,"held_parts"):
                held.update(controller.held_parts)
            elif controller.status.state != "completed" and controller.status.stage in ("lift","transport","lower","open"):
                held.add("cover")
        return tuple(sorted(held))

    def _available(self):
        return tuple(a for a in ("human","robot") if a != "human" or (self.worker.available and self.scenario.present))

    def _observe(self):
        # Read participants from actual atomic ledger locks rather than from
        # controller keys (the composite transfer has one controlling recipe).
        busy=self.coordinator.active_agents
        attempts={a.id:a.task_id for a in self.coordinator.attempts}
        agents = tuple(AgentObservation(a,available=a in self._available(),
            busy=a in busy,active_task=attempts[busy[a]] if a in busy else None)
            for a in ("human","robot"))
        obs = self.sensor.observe(self.tick,agents,self.coordinator.observations())
        self.belief = self.estimator.update(obs)
        if self.predictor is not None:
            self.belief,self.predictor_evidence=self.predictor.adjust_with_evidence(obs,self.belief,self.nominal)
        return obs

    def _dispatch(self,snapshot):
        if not self.safety.permit_motion or self.parking is not None or (self.active and not self.parallel and not self.workspace_guarded):
            return
        for _ in range(2):
            raw = self.coordinator.candidates(snapshot,held_parts=self._held(),available_agents=self._available())
            mask = self._admission_mask(snapshot) if self.workspace_guarded else {}
            candidates = self.coordinator.candidates(snapshot,held_parts=self._held(),available_agents=self._available(),runtime_ineligible=mask)
            candidates = self.safety.evaluate(snapshot,candidates)
            if not any(c.feasible for c in candidates):
                if self.workspace_guarded and not self.active and any(c.feasible and (c.executor_id=="human" or self.staged_handover and c.task_id=="A3") for c in raw):
                    self._request_parking()
                return
            obs = self._observe()
            result = self.arbiter.arbitrate(obs,self.belief,candidates,self._available(),self.leader)
            self.leader = result.selection.leader_id
            decision_record=asdict(result)
            if self.predictor_evidence is not None:
                decision_record["predictor_evidence"]=asdict(self.predictor_evidence)
            self.decisions.append(decision_record)
            action = next((c for c in candidates if c.action_id==result.decision.selected_action_id and c.feasible),None)
            if action is None: return
            attempt = self.coordinator.dispatch(action.task_id,action.executor_id,snapshot,
                held_parts=self._held(),available_agents=self._available(),runtime_ineligible=mask)
            if self.staged_handover and action.task_id=="A3":
                from .task.handover import StagedHandover
                controller=StagedHandover(self.backend,seed=self.config.seed+attempt.number-1,motion=self.motion,
                    supervisor=self.safety,allow_staged_resume=attempt.number>1)
            elif action.executor_id=="human":
                if self.worker_runtime is not None:
                    self.worker_runtime.begin_attempt(action.task_id,attempt.number,self.nominal[(action.task_id,"human")],tick=self.tick)
                if action.task_id=="A8":
                    from .human.inspection import HumanInspectionController
                    controller=HumanInspectionController(self.backend,motion=self.motion)
                else:
                    controller=HumanTaskController(self.backend,action.task_id,motion=self.motion)
            else:
                from .robot.execution import robot_task_controller
                options={"attempt_id":attempt.id} if action.task_id=="A7" else {}
                controller=robot_task_controller(self.backend,action.task_id,seed=self.config.seed+attempt.number-1,**options)
            self.active[action.executor_id]={"attempt":attempt,"controller":controller,"phase":"run","since":self.tick}
            if action.executor_id=="robot":self.scenario.assign_robot(attempt)
            if self.tail_overlap and action.task_id=="A2" and "human" in self.active:
                self._tail_admitted=True
                self._workspace_event("tail_overlap_admitted","A1 retreat corridor verified; A2 independent reservation acquired")
            self._last_progress=self.tick
            if not self.parallel: return

    def _workspace_event(self,kind,reason):
        self.workspace_events.append({"tick":self.tick,"kind":kind,"reason":str(reason)})

    def _park_proofs(self):
        from .robot.parking import is_robot_parked
        from .task.workspace import is_human_parked
        return is_robot_parked(self.backend),is_human_parked(self.backend)

    def _admission_mask(self,snapshot):
        robot_parked,human_parked=(False,False) if self.active or self.parking is not None else self._park_proofs()
        mask=self.workspace.runtime_ineligible(snapshot,active_agents=tuple(self.coordinator.active_agents),
            robot_parked=robot_parked,human_parked=human_parked,parking_active=self.parking is not None)
        if self.staged_handover and not self.active and self.parking is None:
            if not (robot_parked and human_parked):
                mask[("A3","robot")]="handover requires both actual park proofs before admission"
            else:
                from .task.handover import SOURCE_LEFT, STAGED_LEFT
                from .task.graph import LEFT
                from .task.verification import verify_placement
                allowed=(SOURCE_LEFT,STAGED_LEFT,LEFT) if any(a.task_id=="A3" for a in self.coordinator.attempts) else (SOURCE_LEFT,)
                if not any(verify_placement(p,snapshot,held_parts=frozenset(self._held())).passed for p in allowed):
                    mask[("A3","robot")]="handover source not on a validated support"
        if self.tail_overlap:
            # Experimental scheduling condition: deliberately hold A2 until A1
            # has run first, allowing the independently proven tail route only.
            # All graph, reservation and native safety gates remain unchanged.
            a1=self.coordinator.statuses["A1"]
            if a1 is TaskStatus.PENDING or (a1 is not TaskStatus.SUCCEEDED and not self.active):
                mask[("A2","robot")]="tail overlap condition: A1 first"
            if not self._tail_admitted and set(self.active)=={"human"}:
                info=self.active["human"]
                if info["attempt"].task_id=="A1" and info["phase"]=="run":
                    from .task.overlap import admit_a1_a2_tail
                    proof=admit_a1_a2_tail(self.backend,layout=self.layout_asset,human_controller=info["controller"],
                        safety_reading=self.safety.observe(refresh_kinematics=True),robot_idle=True,held_parts=self._held())
                    if proof.admitted: mask.pop(("A2","robot"),None)
        if mask!=self.workspace_mask:
            self.workspace_mask=dict(mask)
            self._workspace_event("admission_changed",json.dumps({f"{k[0]}:{k[1]}":v for k,v in sorted(mask.items())},sort_keys=True))
        return mask

    def _tail_continues(self):
        if not self._tail_admitted or not self.active:
            return True
        human=self.active.get("human")
        robot=self.active.get("robot")
        if robot is None:
            # Robot ended first: no new dispatch is permitted by ordinary guard.
            # Human must still remain in the admitted A1 route until it ends.
            if human is None: return True
        elif robot["attempt"].task_id!="A2":
            return False
        if human is None:
            from .task.workspace import is_human_parked
            return is_human_parked(self.backend)
        from .task.overlap import a1_tail_continuation
        return (human["attempt"].task_id=="A1" and human["phase"] in ("run","verify") and
            a1_tail_continuation(self.backend,human_controller=human["controller"]))

    def _request_parking(self):
        robot_parked,human_parked=self._park_proofs()
        if robot_parked or not human_parked or self._held() or self.active or not self.safety.permit_motion:
            return
        from .robot.parking import RobotParkingController
        self.parking=RobotParkingController(self.backend,seed=self.config.seed)
        self._last_progress=self.tick
        self._workspace_event("parking_started","robot clear pose required before human task")

    def _update_parking(self):
        if self.parking is None or not self.parking.status.terminal:
            return
        status=self.parking.status
        self._workspace_event("parking_"+status.state,status.reason)
        self.parking=None
        self._last_progress=self.tick
        if status.state!="completed" or not self._park_proofs()[0]:
            self._completion="robot parking failed; workspace withheld"

    def _submit(self,attempt,success):
        duration=max(self.backend.dt_ns/1e9,(self.tick-attempt.started_tick)*self.backend.dt_ns/1e9)
        report=OutcomeReport(attempt.executor_id,attempt.task_id,attempt.number,self.tick,duration,success)
        if attempt.executor_id=="human" and self.worker_runtime is not None:
            self.worker_runtime.end_attempt(attempt.task_id,attempt.number,tick=self.tick,success=success)
            self.worker=self.worker_runtime.state
        self.sensor.submit(report,now_tick=self.tick); self.outcomes.append(asdict(report))
        if attempt.executor_id=="robot":self.scenario.finish_robot(self.tick,attempt)
        # Offline physical evidence is not part of the observation or belief.
        info=self.active.get(attempt.executor_id)
        if info is not None:
            ctl=info["controller"]
            trace={"attempt_id":attempt.id,"result":asdict(report),
                "controller_status":asdict(ctl.status),"held_parts":list(ctl.held_parts),
                "stage_events":[asdict(e) for e in getattr(ctl,"events",())],
                "components":[asdict(e) for e in getattr(ctl,"component_results",())]}
            if self.staged_handover and attempt.task_id=="A3":
                trace.update(participants=["human","robot"],duration_accounting="composite_attempt")
            self.execution_trace.append(trace)
        self._last_progress=self.tick

    def _cancel_active(self,reason):
        if self.parking is not None:
            self.parking.cancel()
        for info in self.active.values():
            if info["phase"]=="run" or (self.staged_handover and info["attempt"].task_id=="A3" and info["phase"]=="verify"):
                info["controller"].cancel()
                info["phase"]="cancel"
                info["reason"]=reason

    def _update_attempts(self,snapshot):
        for agent,info in list(self.active.items()):
            attempt=info["attempt"]
            ctl=info["controller"]
            phase=info["phase"]
            # The scheduler, not the robot controller or policy, owns A7's
            # consecutive-tick intermediate physical verification window.
            if phase=="run" and attempt.task_id=="A7" and getattr(ctl,"awaiting_intermediate",False):
                result=self.coordinator.sample_intermediate(attempt.id,snapshot,held_parts=self._held())
                if result.attempt.status is TaskStatus.RECOVERING:
                    ctl.cancel()
                    info.update(phase="recover",since=self.tick)
                    self._submit(attempt,False)
                    phase="recover"
                elif result.completed:
                    ctl.acknowledge_intermediate(result,snapshot=snapshot)
            if phase in ("run","cancel") and ctl.status.terminal:
                if ctl.status.state=="completed" and phase=="run":
                    if attempt.task_id=="A8" and not getattr(ctl,"inspection_verified",False):
                        self.coordinator.fail(attempt.id,snapshot,"inspection evidence missing")
                        info.update(phase="recover",since=self.tick)
                        self._submit(attempt,False)
                    else:
                        if attempt.task_id=="A8":
                            self.coordinator.mark_inspection_done(attempt.id,snapshot)
                        self.coordinator.mark_execution_done(attempt.id,snapshot)
                        info.update(phase="verify",since=self.tick)
                else:
                    self.coordinator.fail(attempt.id,snapshot,info.get("reason",ctl.status.reason or "controller failure"))
                    info.update(phase="recover",since=self.tick)
                    self._submit(attempt,False)
            if info["phase"]=="verify":
                result=self.coordinator.sample(attempt.id,snapshot,held_parts=self._held())
                if result.completed:
                    self._submit(attempt,True); del self.active[agent]; continue
                if result.attempt.status is TaskStatus.RECOVERING:
                    info.update(phase="recover",since=self.tick)
                    self._submit(attempt,False)
                elif self.tick-info["since"]>2500:
                    self.coordinator.fail(attempt.id,snapshot,"physical verification timed out")
                    info.update(phase="recover",since=self.tick)
                    self._submit(attempt,False)
            if info["phase"]=="recover":
                try:
                    safe=ctl.safe_to_release() if self.staged_handover and attempt.task_id=="A3" else True
                    self.coordinator.confirm_safe_release(attempt.id,snapshot,held_parts=self._held(),controllers_safe=safe)
                except TaskConflict:
                    if self.tick-info["since"]>1000:
                        self._completion="unsafe recovery; reservations retained"
                else:
                    del self.active[agent]

    @property
    def manual_interruption_available(self):
        """One bounded, logged stop per guarded sequential episode.

        Keep the external-stop latch solely owned by this actor. Configured
        interruptions, dynamic intrusion and tail overlap are incompatible.
        """
        return (self.workspace_guarded and not self.parallel and not self.tail_overlap
                and self.intrusion is None and self.interrupt_at is None
                and not self.finished and not self._manual_stop_used
                and self.tick >= 300 and self.safety.permit_motion
                and self.tick + 1 < self.config.max_steps)

    def request_manual_interruption(self, ticks):
        if type(ticks) is not int or not 1 <= ticks <= 5000:
            raise ValueError("interruption duration must be 1..5000 physics ticks")
        if not self.manual_interruption_available or self.tick + ticks >= self.config.max_steps:
            raise ValueError("manual interruption unavailable for this state or horizon")
        self._manual_stop = (self.tick, self.tick + ticks)
        self._manual_stop_used = True
        self.scenario._event(self.tick, "manual_interruption_requested",
                             end_tick=self.tick + ticks, duration_ticks=ticks)

    def _tick(self):
        if self.scenario.update_attendance(self.tick,human_busy="human" in self.coordinator.active_agents):
            self._last_progress=self.tick
        if self.tick < 300:
            self.backend.step()
            if self.worker_runtime is not None:
                self.worker_runtime.advance_tick(tick=self.tick,working=False)
                self.worker=self.worker_runtime.state
            if self.tick>=self.config.max_steps: self._completion="episode limit reached"
            return
        if self.interrupt_at is not None:
            if not self._used_interruption and self.tick>=self.interrupt_at:
                self.safety.request_stop("configured interruption")
                self._used_interruption=True; self._interruption=True
            if self._interruption and self.tick>=self.interrupt_at+self.interrupt_length:
                self.safety.clear_external_stop(); self._interruption=False
        if self._manual_stop is not None:
            start, end = self._manual_stop
            if self.tick == start:
                self.safety.request_stop("manual research interruption")
                self.scenario._event(self.tick, "manual_interruption_started")
            if self.tick >= end:
                self.safety.clear_external_stop()
                self.scenario._event(self.tick, "manual_interruption_request_cleared")
                self._manual_stop = None
        # The environment actor is advanced even while agents are stopped, so
        # native separation can clear and trigger independent hysteretic resume.
        if self.intrusion is not None:
            intrusion_status=self.intrusion.prepare_tick()
            if intrusion_status.stage=="blocked":
                self.safety.request_stop("intrusion endpoint preflight blocked")
                self._completion="intrusion script blocked; task reservations retained if unsafe"
        reading=self.safety.observe(refresh_kinematics=self.intrusion is not None)
        self._measure_clearance(reading)
        if not self.safety.permit_motion:
            self._cancel_active("protective stop")
        if self.tick-self._last_dispatch_check>=25:
            self._last_dispatch_check=self.tick
            self._dispatch(self.backend.snapshot())
        prepared=[]
        handover_human_working=False
        # Only human mocap commands are rolled back if a pre-step safety check stops motion.
        mocap_before=self.backend.data.mocap_pos.copy()
        quat_before=self.backend.data.mocap_quat.copy()
        if self.safety.permit_motion:
            parking_prepared=False
            if self.parking is not None and not self.parking.status.terminal:
                if self.workspace_guarded:
                    self.parking.set_speed_factor(reading.speed_limit_factor)
                parking_prepared=self.parking.prepare_tick()
            for agent in ("human","robot"):
                info=self.active.get(agent)
                if info is None or info["phase"]!="run": continue
                ctl=info["controller"]
                if self.workspace_guarded:
                    if agent=="human":
                        pace=reading.speed_limit_factor if self.worker_runtime is None else self.worker_runtime.speed_factor(reading.speed_limit_factor)
                        self.motion.set_speed_factor(pace)
                    else:
                        ctl.set_speed_factor(reading.speed_limit_factor)
                for _ in range(8):
                    if ctl.status.terminal: break
                    if ctl.prepare_tick():
                        prepared.append(agent)
                        if self.staged_handover and info["attempt"].task_id=="A3" and ctl.phase=="donor":
                            handover_human_working=True
                        break
                else:
                    ctl.cancel()
            preflight=self.safety.observe(refresh_kinematics=True)
            self._measure_clearance(preflight)
            if self._tail_admitted and not self._tail_continues():
                self._tail_fault=True
                self.safety.request_stop("tail overlap continuation proof lost")
                self._workspace_event("tail_overlap_failed","continuous retreat or park proof lost")
                self.safety.observe()
            if not self.safety.permit_motion:
                self.backend.data.mocap_pos[:]=mocap_before
                self.backend.data.mocap_quat[:]=quat_before
                self._cancel_active("protective stop before shared step")
                prepared=[]
                handover_human_working=False
                parking_prepared=False
        else:
            parking_prepared=False
        if len(prepared)==2: self.overlap_ticks+=1
        if "robot" in prepared:
            info=self.active["robot"]
            self.scenario.apply_prepared_gripper_fault(self.backend,info["attempt"],info["controller"])
        snapshot=self.backend.step()
        if parking_prepared:
            self.park_ticks+=1
            self.parking.finish_tick()
        for agent in prepared: self.active[agent]["controller"].finish_tick()
        self._measure_clearance(self.safety.observe())
        if not self.safety.permit_motion:
            self._cancel_active("protective stop during shared step")
        working="human" in prepared or handover_human_working
        if self.worker_runtime is not None:
            self.worker_runtime.advance_tick(tick=self.tick,working=working)
            self.worker=self.worker_runtime.state
        else:
            self.worker=self.worker_model.advance(self.worker,self.backend.dt_ns/1e9,work_fraction=float(working),
                workload=float(working))
        self._update_attempts(snapshot)
        self._update_parking()
        if self._tail_admitted and not self.active:
            self._tail_admitted=False
            self._workspace_event("tail_overlap_ended","both task attempts released")
        if self.tick%25==0: self._observe()
        if (not self.active and self.parking is None and (self.intrusion is None or self.intrusion.status.stage=="complete")
                and not self.scenario.waiting_for_return(self.tick)
                and self.tick-self._last_progress>=max(500,self.delay+25)):
            self._observe()
            if self._tail_fault:
                self._completion="tail overlap proof failed; motion withheld"
            elif self.coordinator.complete:
                self._completion="assembly complete" if self._verified_assembly(snapshot) else "assembly verification lost after inspection"
            else:
                self._completion="partial episode: no remaining validated feasible tasks"
        if self.tick>=self.config.max_steps:
            self._cancel_active("episode limit")
            self.coordinator.expire(snapshot)
            for info in self.active.values():
                if info["phase"] in ("cancel", "verify"):
                    self._submit(info["attempt"],False)
                    info.update(phase="recover",since=self.tick)
            self._completion="episode limit reached"

    def _measure_clearance(self,reading):
        value=reading.human_robot_distance_m
        if value is not None:
            self.minimum_clearance_m=value if self.minimum_clearance_m is None else min(self.minimum_clearance_m,value)
        obstacle=reading.obstacle_distance_m
        if obstacle is not None:
            self.minimum_obstacle_clearance_m=obstacle if self.minimum_obstacle_clearance_m is None else min(self.minimum_obstacle_clearance_m,obstacle)

    def _verified_assembly(self,snapshot):
        from .task.verification import verify_placements
        return self.coordinator.complete and not self.active and self.parking is None and verify_placements(
            self.graph.by_id["A8"].completion,snapshot,held_parts=self._held()).passed

    def advance(self,steps=1):
        if type(steps) is not int or steps<1: raise ValueError("steps must be a positive integer")
        for _ in range(steps):
            if self.finished: break
            self._tick()
        return self.record()

    def reset(self):
        self.backend.reset(); self._initialize(); return self.record()

    def record(self):
        d=self.backend.data
        stage={a:{**asdict(info["controller"].status),"task_id":info["attempt"].task_id,"phase":info["phase"]} for a,info in sorted(self.active.items())}
        if self.staged_handover and "robot" in self.active and self.active["robot"]["attempt"].task_id=="A3":
            transfer=stage["robot"].get("transfer_phase")
            stage["human"]={**stage["robot"],"role":"donor","commanding":transfer=="donor" and stage["robot"]["phase"]=="run"}
            stage["robot"].update(role="recipient",commanding=transfer=="recipient" and stage["robot"]["phase"]=="run")
            for participant in ("human","robot"):
                if not stage[participant]["commanding"]:
                    stage[participant]["stage"]="reserved / no motion command"
        if self.parking is not None:
            stage["robot"]=asdict(self.parking.status)
        state={"collaboration":{"status":"ended" if self.finished else "running",
            "reason":self.completion_reason,"tasks":{k:v.value for k,v in self.coordinator.statuses.items()},
            "active":stage,"leader":self.leader,"validated_capabilities":[list(x) for x in self.capabilities],
            "layout_asset":self.layout_asset,"full_assembly_profile":self.full_assembly,
            "overlap_ticks":self.overlap_ticks,"overlap_s":self.overlap_ticks*self.backend.dt_ns/1e9,
            "workspace_guarded":self.workspace_guarded,"worker_pacing":self.worker_pacing,"tail_overlap":self.tail_overlap,
            "staged_handover":self.staged_handover,"executor_reservations":dict(self.coordinator.active_agents),"minimum_clearance_m":self.minimum_clearance_m,
            "minimum_obstacle_clearance_m":self.minimum_obstacle_clearance_m,"intrusion":asdict(self.intrusion.status) if self.intrusion is not None else None,
            "park_ticks":self.park_ticks,"parking_active":self.parking is not None,"workspace_events":len(self.workspace_events),
            "workspace_mask":{f"{k[0]}:{k[1]}":v for k,v in sorted(self.workspace_mask.items())},
            "outcomes":list(self.outcomes),"decision_count":len(self.decisions),
            "latest_decision":self.decisions[-1] if self.decisions else None,
            "belief":asdict(self.belief) if self.belief else None,
            "safety":asdict(self.safety.last_reading) if self.safety.last_reading is not None else None,
            "safety_events":len(self.safety.events),
            "assembly_complete":self._verified_assembly(self.backend.snapshot()) if self.coordinator.complete else False,
            "reservations":dict(self.coordinator.reservations)},
            "tick":self.tick,"time_s":self.time_s,"physics_time_s":float(d.time),
            "qpos":d.qpos.tolist(),"qvel":d.qvel.tolist(),"body_positions":d.xpos.tolist(),"contacts":int(d.ncon)}
        if self.absences or self.grasp_fault or self.missing_cover or self.sensor_missing or self.sensor_noise or self._manual_stop_used:
            state["collaboration"]["scenario"]={"human_available": "human" in self._available(),"events":len(self.scenario.events)}
        if self.predictor_evidence is not None:
            state["collaboration"]["predictor_evidence"]=asdict(self.predictor_evidence)
        state["state_sha256"]=hashlib.sha256(json.dumps(state,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
        return state

    def research_record(self):
        return {"config":self.config.to_dict(),"config_sha256":self.config.fingerprint,
                "decision_trace":list(self.decisions),"outcome_trace":list(self.outcomes),
                "private_worker_trace":self.worker_runtime.private_records() if self.worker_runtime is not None else [],
                "execution_trace":list(self.execution_trace),
                "task_events":[asdict(x) for x in self.coordinator.events],
                "workspace_events":list(self.workspace_events),
                "intrusion_events":[asdict(x) for x in self.intrusion.events] if self.intrusion is not None else [],
                "safety_events":[asdict(x) for x in self.safety.events],
                "scenario_events":list(self.scenario.events),"private_scenario_trace":list(self.scenario.private_draws),
                "final":self.record()}






