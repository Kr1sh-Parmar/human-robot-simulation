"""Append-only, ordered event journal with immutable events."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .clock import FixedStepClock, require_int
from .contracts import Scalar, require_name, require_number


@dataclass(frozen=True, slots=True)
class Event:
    seq: int
    tick: int
    time_ns: int
    kind: str
    source: str
    details: tuple[tuple[str, Scalar], ...] = ()

    def __post_init__(self) -> None:
        for field in ("seq", "tick", "time_ns"):
            require_int(getattr(self, field), field)
        for field in ("kind", "source"):
            require_name(getattr(self, field), field)
        pairs = tuple(tuple(pair) for pair in self.details)
        keys: set[str] = set()
        for pair in pairs:
            if len(pair) != 2:
                raise ValueError("details must be key/value pairs")
            key, value = pair
            require_name(key, "detail key")
            if key in keys:
                raise ValueError("duplicate detail key")
            keys.add(key)
            if type(value) not in (str, int, float, bool, type(None)):
                raise ValueError("detail values must be scalars")
            if type(value) is float:
                require_number(value, "event value")
        object.__setattr__(self, "details", tuple(sorted(pairs)))


class EventLog:
    """Trusted writer owns the log. Policies never receive the raw journal."""

    __slots__ = ("_events", "_dt_ns")

    def __init__(self) -> None:
        self._events: list[Event] = []
        self._dt_ns: int | None = None

    def emit(self, clock: FixedStepClock, kind: str, source: str,
             details: Mapping[str, Scalar] | None = None) -> Event:
        if type(clock) is not FixedStepClock:
            raise ValueError("clock must be a FixedStepClock")
        if self._dt_ns is not None and self._dt_ns != clock.dt_ns:
            raise ValueError("clock timestep changed within journal")
        if self._events and clock.tick < self._events[-1].tick:
            raise ValueError("event tick reversed")
        event = Event(len(self._events), clock.tick, clock.time_ns,
                      kind, source, tuple((details or {}).items()))
        self._events.append(event)
        self._dt_ns = clock.dt_ns
        return event

    def snapshot(self) -> tuple[Event, ...]:
        return tuple(self._events)

    def __len__(self) -> int:
        return len(self._events)
