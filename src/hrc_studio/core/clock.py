"""Integer-valued simulation time, independent of wall time and renderer."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

NS_PER_SECOND = 1_000_000_000


def require_int(value: int, name: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True, slots=True)
class FixedStepClock:
    """Each tick advances exactly dt_ns nanoseconds. Never accumulates floats."""

    dt_ns: int = 2_000_000
    tick: int = 0

    def __post_init__(self) -> None:
        require_int(self.dt_ns, "dt_ns", 1)
        require_int(self.tick, "tick")

    @classmethod
    def from_seconds(cls, dt_s: float | str | Decimal) -> FixedStepClock:
        """Reject sub-nanosecond timesteps instead of silently rounding."""
        try:
            ns = Decimal(str(dt_s)) * NS_PER_SECOND
            if not ns.is_finite() or ns != ns.to_integral_value():
                raise ValueError("timestep must be an integer number of nanoseconds")
            return cls(int(ns))
        except InvalidOperation as exc:
            raise ValueError("invalid timestep") from exc

    @property
    def time_ns(self) -> int:
        return self.dt_ns * self.tick

    @property
    def time_s(self) -> float:
        return self.time_ns / NS_PER_SECOND

    @property
    def dt_s(self) -> float:
        return self.dt_ns / NS_PER_SECOND

    def advance(self, steps: int = 1) -> FixedStepClock:
        require_int(steps, "steps")
        return FixedStepClock(self.dt_ns, self.tick + steps)

    def reset(self) -> FixedStepClock:
        return FixedStepClock(self.dt_ns)
