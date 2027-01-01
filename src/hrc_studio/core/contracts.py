"""Data-only core interfaces separating physical truth from policy information.

Trusted observation adapters receive physical/latent state. Allocation and
authority plugins only receive immutable observations, beliefs and candidates.
These contracts are an API boundary, not a security sandbox for untrusted
Python code.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol, TypeAlias, runtime_checkable

from .clock import require_int

Vec3: TypeAlias = tuple[float, float, float]
QuatWXYZ: TypeAlias = tuple[float, float, float, float]
Scalar: TypeAlias = str | int | float | bool | None


def require_name(value: str, name: str) -> None:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def require_number(value: float, name: str) -> None:
    try:
        finite = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{name} must be a finite number")


def require_probability(value: float, name: str) -> None:
    require_number(value, name)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} outside [0, 1]")


def require_bool(value: bool, name: str) -> None:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")


def numeric_tuple(values: tuple[float, ...], name: str, length: int | None = None) -> tuple[float, ...]:
    result = tuple(values)
    if not result or (length is not None and len(result) != length):
        raise ValueError(f"invalid {name} dimension")
    for value in result:
        require_number(value, name)
    return tuple(map(float, result))


def typed_tuple(items: tuple, item_type: type, name: str) -> tuple:
    result = tuple(items)
    if any(type(item) is not item_type for item in result):
        raise ValueError(f"{name} must contain {item_type.__name__} values")
    return result


def require_unique(values: tuple[str, ...], name: str) -> None:
    if len(set(values)) != len(values):
        raise ValueError(f"duplicate {name}")


@dataclass(frozen=True, slots=True)
class JointState:
    joint_id: str
    position: tuple[float, ...]
    velocity: tuple[float, ...]

    def __post_init__(self) -> None:
        require_name(self.joint_id, "joint_id")
        object.__setattr__(self, "position", numeric_tuple(self.position, "position"))
        object.__setattr__(self, "velocity", numeric_tuple(self.velocity, "velocity"))


@dataclass(frozen=True, slots=True)
class BodyState:
    body_id: str
    position_m: Vec3
    orientation_wxyz: QuatWXYZ
    linear_velocity_mps: Vec3 = (0., 0., 0.)
    angular_velocity_radps: Vec3 = (0., 0., 0.)

    def __post_init__(self) -> None:
        require_name(self.body_id, "body_id")
        for name, length in (
            ("position_m", 3), ("orientation_wxyz", 4),
            ("linear_velocity_mps", 3), ("angular_velocity_radps", 3),
        ):
            object.__setattr__(self, name, numeric_tuple(getattr(self, name), name, length))
        if not math.isclose(sum(x*x for x in self.orientation_wxyz), 1.0, abs_tol=1e-3):
            raise ValueError("orientation_wxyz must be a unit quaternion")


@dataclass(frozen=True, slots=True)
class ContactState:
    body_a: str
    body_b: str
    distance_m: float
    position_m: Vec3
    normal_force_n: float | None = None

    def __post_init__(self) -> None:
        require_name(self.body_a, "body_a")
        require_name(self.body_b, "body_b")
        require_number(self.distance_m, "distance_m")
        object.__setattr__(self, "distance_m", float(self.distance_m))
        object.__setattr__(self, "position_m", numeric_tuple(self.position_m, "position_m", 3))
        if self.normal_force_n is not None:
            require_number(self.normal_force_n, "normal_force_n")
            object.__setattr__(self, "normal_force_n", float(self.normal_force_n))


@dataclass(frozen=True, slots=True)
class PhysicsSnapshot:
    """Private engine state summary for trusted code and state recording."""

    tick: int
    time_ns: int
    joint_states: tuple[JointState, ...] = ()
    body_states: tuple[BodyState, ...] = ()
    contacts: tuple[ContactState, ...] = ()

    def __post_init__(self) -> None:
        require_int(self.tick, "tick")
        require_int(self.time_ns, "time_ns")
        for name, item_type in (
            ("joint_states", JointState), ("body_states", BodyState), ("contacts", ContactState),
        ):
            object.__setattr__(self, name, typed_tuple(getattr(self, name), item_type, name))
        require_unique(tuple(item.joint_id for item in self.joint_states), "joint IDs")
        require_unique(tuple(item.body_id for item in self.body_states), "body IDs")


@dataclass(frozen=True, slots=True)
class LatentHumanState:
    """Synthetic human truth; never forwarded directly to a policy."""

    agent_id: str
    fatigue: float
    workload: float
    skill: float
    available: bool
    error_probability: float

    def __post_init__(self) -> None:
        require_name(self.agent_id, "agent_id")
        for field in ("fatigue", "workload", "skill", "error_probability"):
            require_probability(getattr(self, field), field)
            object.__setattr__(self, field, float(getattr(self, field)))
        require_bool(self.available, "available")


@dataclass(frozen=True, slots=True)
class AgentObservation:
    """Only measured or reported fields; None means missing/unknown."""

    agent_id: str
    available: bool | None = None
    busy: bool | None = None
    active_task: str | None = None
    progress: float | None = None
    observed_end_effector_m: Vec3 | None = None

    def __post_init__(self) -> None:
        require_name(self.agent_id, "agent_id")
        for field in ("available", "busy"):
            value = getattr(self, field)
            if value is not None:
                require_bool(value, field)
        if self.active_task is not None:
            require_name(self.active_task, "active_task")
        if self.progress is not None:
            require_probability(self.progress, "progress")
            object.__setattr__(self, "progress", float(self.progress))
        if self.observed_end_effector_m is not None:
            object.__setattr__(self, "observed_end_effector_m",
                               numeric_tuple(self.observed_end_effector_m, "observed_end_effector_m", 3))


@dataclass(frozen=True, slots=True)
class TaskObservation:
    task_id: str
    status: str
    attempt: int = 0

    def __post_init__(self) -> None:
        require_name(self.task_id, "task_id")
        require_name(self.status, "status")
        require_int(self.attempt, "attempt")


@dataclass(frozen=True, slots=True)
class ObservedFeature:
    """Named scalar from a registered observation channel.

    Observation plugins must document provenance and exclude hidden state.
    A channel-specific timestamp allows delayed readings to be represented.
    """

    name: str
    value: Scalar
    observed_tick: int
    unit: str = "1"

    def __post_init__(self) -> None:
        require_name(self.name, "name")
        require_name(self.unit, "unit")
        require_int(self.observed_tick, "observed_tick")
        if type(self.value) not in (str, int, float, bool, type(None)):
            raise ValueError("feature value must be scalar")
        if type(self.value) is float:
            require_number(self.value, "value")


@dataclass(frozen=True, slots=True)
class Observation:
    """Immutable policy-visible projection of the simulation."""

    tick: int
    time_ns: int
    agents: tuple[AgentObservation, ...] = ()
    tasks: tuple[TaskObservation, ...] = ()
    features: tuple[ObservedFeature, ...] = ()

    def __post_init__(self) -> None:
        require_int(self.tick, "tick")
        require_int(self.time_ns, "time_ns")
        for name, item_type in (
            ("agents", AgentObservation), ("tasks", TaskObservation), ("features", ObservedFeature),
        ):
            object.__setattr__(self, name, typed_tuple(getattr(self, name), item_type, name))
        require_unique(tuple(item.agent_id for item in self.agents), "observed agent IDs")
        require_unique(tuple(item.task_id for item in self.tasks), "observed task IDs")
        require_unique(tuple(item.name for item in self.features), "observation channels")
        if any(feature.observed_tick > self.tick for feature in self.features):
            raise ValueError("future observation isn't available")


@dataclass(frozen=True, slots=True)
class PerformanceBelief:
    agent_id: str
    task_id: str
    duration_mean_s: float
    duration_sd_s: float
    failure_probability: float

    def __post_init__(self) -> None:
        require_name(self.agent_id, "agent_id")
        require_name(self.task_id, "task_id")
        for name in ("duration_mean_s", "duration_sd_s"):
            value = getattr(self, name)
            require_number(value, name)
            if value < 0.0:
                raise ValueError(f"{name} must be nonnegative")
            object.__setattr__(self, name, float(value))
        require_probability(self.failure_probability, "failure_probability")
        object.__setattr__(self, "failure_probability", float(self.failure_probability))


@dataclass(frozen=True, slots=True)
class Belief:
    tick: int
    model_id: str
    estimates: tuple[PerformanceBelief, ...] = ()

    def __post_init__(self) -> None:
        require_int(self.tick, "tick")
        require_name(self.model_id, "model_id")
        object.__setattr__(self, "estimates", typed_tuple(self.estimates, PerformanceBelief, "estimates"))
        keys = [(item.agent_id, item.task_id) for item in self.estimates]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate agent/task belief")


@dataclass(frozen=True, slots=True)
class ActionCandidate:
    action_id: str
    kind: str
    task_id: str | None = None
    executor_id: str | None = None
    feasible: bool = True
    rejection_reason: str | None = None

    def __post_init__(self) -> None:
        require_name(self.action_id, "action_id")
        require_name(self.kind, "kind")
        for field in ("task_id", "executor_id", "rejection_reason"):
            value = getattr(self, field)
            if value is not None:
                require_name(value, field)
        require_bool(self.feasible, "feasible")
        if self.feasible == (self.rejection_reason is not None):
            raise ValueError("rejection reason required exactly for infeasible action")


@dataclass(frozen=True, slots=True)
class ActionEvaluation:
    candidate: ActionCandidate
    expected_loss: float | None = None
    tail_loss: float | None = None
    score: float | None = None

    def __post_init__(self) -> None:
        if type(self.candidate) is not ActionCandidate:
            raise ValueError("candidate must be an ActionCandidate")
        for field in ("expected_loss", "tail_loss", "score"):
            value = getattr(self, field)
            if value is not None:
                require_number(value, field)
                object.__setattr__(self, field, float(value))


@dataclass(frozen=True, slots=True)
class Decision:
    tick: int
    policy_id: str
    leader_id: str
    selected_action_id: str | None
    evaluations: tuple[ActionEvaluation, ...]
    reason: str

    def __post_init__(self) -> None:
        require_int(self.tick, "tick")
        for name in ("policy_id", "leader_id", "reason"):
            require_name(getattr(self, name), name)
        object.__setattr__(self, "evaluations", typed_tuple(self.evaluations, ActionEvaluation, "evaluations"))
        keys = tuple(item.candidate.action_id for item in self.evaluations)
        require_unique(keys, "action evaluations")
        if self.selected_action_id is not None:
            require_name(self.selected_action_id, "selected_action_id")
            if not any(item.candidate.action_id == self.selected_action_id and item.candidate.feasible
                       for item in self.evaluations):
                raise ValueError("selected action must be represented and feasible")


@dataclass(frozen=True, slots=True)
class AuthoritySelection:
    tick: int
    policy_id: str
    previous_leader_id: str
    leader_id: str
    reason: str

    def __post_init__(self) -> None:
        require_int(self.tick, "tick")
        for field in ("policy_id", "previous_leader_id", "leader_id", "reason"):
            require_name(getattr(self, field), field)


@runtime_checkable
class PhysicsBackend(Protocol):
    def reset(self) -> PhysicsSnapshot: ...
    def step(self, steps: int = 1) -> PhysicsSnapshot: ...
    def snapshot(self) -> PhysicsSnapshot: ...


class ObservationModel(Protocol):
    """Trusted adapter projects private information into public observations."""

    def observe(self, snapshot: PhysicsSnapshot, worker: LatentHumanState) -> Observation: ...


class BeliefEstimator(Protocol):
    def update(self, observation: Observation) -> Belief: ...


class AllocationPolicy(Protocol):
    def choose(self, observation: Observation, belief: Belief,
               candidates: tuple[ActionCandidate, ...], leader_id: str) -> Decision: ...


class AuthorityPolicy(Protocol):
    def select(self, observation: Observation, belief: Belief,
               available_leaders: tuple[str, ...], previous_leader_id: str) -> AuthoritySelection: ...


class SafetySupervisor(Protocol):
    """Trusted constraint evaluator; invoked independently of policy scores."""

    def evaluate(self, snapshot: PhysicsSnapshot, candidates: tuple[ActionCandidate, ...]
                 ) -> tuple[ActionCandidate, ...]: ...
