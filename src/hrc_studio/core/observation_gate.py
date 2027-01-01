"""Declared policy-visible channels and input validation.

The gate rejects undeclared channels, entities, units and stale values.
It prevents accidental broad state exposure at the data interface. The trusted
observation adapter is still responsible for obtaining each feature through
the declared source; the gate cannot attest to how a scalar was calculated.
"""
from __future__ import annotations

from dataclasses import dataclass

from .clock import require_int
from .contracts import Observation, require_bool, require_name, require_unique, typed_tuple

AGENT_FIELDS = ("available", "busy", "active_task", "progress", "observed_end_effector_m")


def _names(values: tuple[str, ...], name: str) -> tuple[str, ...]:
    if type(values) is str:
        raise ValueError(f"{name} must be a sequence of names")
    result = tuple(values)
    for value in result:
        require_name(value, name)
    require_unique(result, name)
    return result


@dataclass(frozen=True, slots=True)
class ObservationChannel:
    name: str
    unit: str
    source: str
    required: bool = False
    max_age_ticks: int | None = None

    def __post_init__(self) -> None:
        for field in ("name", "unit", "source"):
            require_name(getattr(self, field), field)
        require_bool(self.required, "required")
        if self.max_age_ticks is not None:
            require_int(self.max_age_ticks, "max_age_ticks")


@dataclass(frozen=True, slots=True)
class ObservationGate:
    allowed_agent_ids: tuple[str, ...] = ()
    allowed_task_ids: tuple[str, ...] = ()
    allowed_agent_fields: tuple[str, ...] = ()
    channels: tuple[ObservationChannel, ...] = ()

    def __post_init__(self) -> None:
        for field in ("allowed_agent_ids", "allowed_task_ids", "allowed_agent_fields"):
            object.__setattr__(self, field, _names(getattr(self, field), field))
        if not set(self.allowed_agent_fields).issubset(AGENT_FIELDS):
            raise ValueError("unrecognized agent observation field")
        object.__setattr__(self, "channels", typed_tuple(self.channels, ObservationChannel, "channels"))
        require_unique(tuple(item.name for item in self.channels), "observation channels")

    def validate(self, observation: Observation) -> Observation:
        """Return the unchanged frozen record, raising on disallowed content.

        Missing feature values are represented by None or absent optional
        channels. A required channel must appear and contain a value. Age is
        measured in simulation ticks, not wall time.
        """
        if type(observation) is not Observation:
            raise ValueError("only policy-visible Observation records may cross the gate")
        for agent in observation.agents:
            if agent.agent_id not in self.allowed_agent_ids:
                raise ValueError(f"undeclared observed agent {agent.agent_id!r}")
            for field in AGENT_FIELDS:
                if field not in self.allowed_agent_fields and getattr(agent, field) is not None:
                    raise ValueError(f"undeclared agent observation field {field!r}")
            if agent.active_task is not None and agent.active_task not in self.allowed_task_ids:
                raise ValueError(f"undeclared active task {agent.active_task!r}")
        for task in observation.tasks:
            if task.task_id not in self.allowed_task_ids:
                raise ValueError(f"undeclared observed task {task.task_id!r}")
        channels = {channel.name: channel for channel in self.channels}
        features = {feature.name: feature for feature in observation.features}
        for feature in observation.features:
            channel = channels.get(feature.name)
            if channel is None:
                raise ValueError(f"undeclared observation channel {feature.name!r}")
            if channel.unit != feature.unit:
                raise ValueError(f"unit mismatch for observation channel {feature.name!r}")
            if feature.value is not None and channel.max_age_ticks is not None:
                if observation.tick - feature.observed_tick > channel.max_age_ticks:
                    raise ValueError(f"stale observation channel {feature.name!r}")
        for channel in self.channels:
            if channel.required and (channel.name not in features or features[channel.name].value is None):
                raise ValueError(f"missing required observation channel {channel.name!r}")
        return observation
