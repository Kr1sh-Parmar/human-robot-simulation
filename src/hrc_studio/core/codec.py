"""Versioned, canonical JSON for trusted core record types.

Deserialization constructs only whitelisted dataclasses. It does not import
arbitrary types or evaluate strings from input files.
"""
from __future__ import annotations

from dataclasses import fields, is_dataclass
from functools import lru_cache
import json
import math
import types
from typing import Union, get_args, get_origin, get_type_hints

from .clock import FixedStepClock
from .contracts import (
    ActionCandidate, ActionEvaluation, AgentObservation, AuthoritySelection,
    Belief, BodyState, ContactState, Decision, JointState, LatentHumanState,
    Observation, ObservedFeature, PerformanceBelief, PhysicsSnapshot,
    TaskObservation,
)
from .events import Event
from .observation_gate import ObservationChannel, ObservationGate
from .rng import KeyedRNG

SCHEMA_VERSION = 1
_SCHEMA_TYPES = {
    "clock": FixedStepClock,
    "rng": KeyedRNG,
    "joint-state": JointState,
    "body-state": BodyState,
    "contact-state": ContactState,
    "physics-snapshot": PhysicsSnapshot,
    "latent-human-state": LatentHumanState,
    "agent-observation": AgentObservation,
    "task-observation": TaskObservation,
    "observed-feature": ObservedFeature,
    "observation": Observation,
    "performance-belief": PerformanceBelief,
    "belief": Belief,
    "action-candidate": ActionCandidate,
    "action-evaluation": ActionEvaluation,
    "decision": Decision,
    "authority-selection": AuthoritySelection,
    "event": Event,
    "observation-channel": ObservationChannel,
    "observation-gate": ObservationGate,
}
_TYPE_SCHEMAS = {kind: name for name, kind in _SCHEMA_TYPES.items()}


def _encode(value: object) -> object:
    if type(value) in _TYPE_SCHEMAS:
        return {field.name: _encode(getattr(value, field.name)) for field in fields(value)}
    if type(value) is tuple:
        return [_encode(item) for item in value]
    if type(value) in (str, int, float, bool, type(None)):
        return value
    raise ValueError(f"unsupported type: {type(value).__name__}")


@lru_cache(maxsize=None)
def _hints(kind: type) -> dict:
    return get_type_hints(kind)


def _decode(value: object, kind: type) -> object:
    origin = get_origin(kind)
    if origin in (Union, types.UnionType):
        options = get_args(kind)
        # Preserve scalar types for unions; e.g. int vs float and bool.
        if type(value) in options:
            return _decode(value, type(value))
        for option in options:
            try:
                return _decode(value, option)
            except (ValueError, TypeError):
                continue
        raise ValueError(f"value does not match union {kind}")
    if origin is tuple:
        if type(value) is not list:
            raise ValueError("expected array")
        args = get_args(kind)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_decode(item, args[0]) for item in value)
        if len(value) != len(args):
            raise ValueError("incorrect tuple length")
        return tuple(_decode(item, item_type) for item, item_type in zip(value, args))
    if kind is float:
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("expected finite number")
        return float(value)
    if kind in (str, int, bool, type(None)):
        if type(value) is not kind:
            raise ValueError(f"expected {kind.__name__}")
        return value
    if kind in _TYPE_SCHEMAS and is_dataclass(kind):
        if type(value) is not dict:
            raise ValueError("expected object")
        expected = {field.name for field in fields(kind)}
        if set(value) != expected:
            raise ValueError(f"incorrect fields for {kind.__name__}: {set(value) ^ expected}")
        hints = _hints(kind)
        return kind(**{name: _decode(value[name], hints[name]) for name in expected})
    raise ValueError(f"unsupported schema type: {kind}")


def to_json(record: object) -> str:
    schema = _TYPE_SCHEMAS.get(type(record))
    if schema is None:
        raise ValueError("unregistered record type")
    return json.dumps(
        {"data": _encode(record), "schema": schema, "version": SCHEMA_VERSION},
        sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True,
    )


def _unique_mapping(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise ValueError(f"non-finite JSON number: {value}")


def from_json(payload: str, expected_type: type | None = None) -> object:
    envelope = json.loads(payload, object_pairs_hook=_unique_mapping,
                          parse_constant=_reject_constant)
    if type(envelope) is not dict or set(envelope) != {"schema", "version", "data"}:
        raise ValueError("invalid schema envelope")
    if type(envelope["version"]) is not int or envelope["version"] != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema version: {envelope['version']!r}")
    if type(envelope["schema"]) is not str or envelope["schema"] not in _SCHEMA_TYPES:
        raise ValueError("unknown schema")
    kind = _SCHEMA_TYPES[envelope["schema"]]
    if expected_type is not None and kind is not expected_type:
        raise ValueError("record type mismatch")
    return _decode(envelope["data"], kind)
