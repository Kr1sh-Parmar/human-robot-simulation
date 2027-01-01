"""Explicitly registered trusted model factories.

A project file identifies a registered factory and version. It cannot load a
module or execute code by naming one. The registry is independent of the UI.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .config import ConfigError, MODEL_ROLES, ModelSpec


@dataclass(frozen=True, slots=True)
class ModelRegistration:
    role: str
    id: str
    version: str
    factory: Callable[[dict], Any]
    validate: Callable[[dict], None]
    required_observations: tuple[str, ...] = ()
    output_units: str = "dimensionless"


class ModelRegistry:
    def __init__(self) -> None:
        self._models: dict[tuple[str, str, str], ModelRegistration] = {}

    def register(self, entry: ModelRegistration) -> None:
        if entry.role not in MODEL_ROLES or not entry.id or not entry.version:
            raise ConfigError("invalid model registration")
        if not callable(entry.factory) or not callable(entry.validate):
            raise ConfigError("model must provide factory and validator")
        key = (entry.role, entry.id, entry.version)
        if key in self._models:
            raise ConfigError(f"model already registered: {key}")
        self._models[key] = entry

    def resolve(self, role: str, spec: ModelSpec) -> ModelRegistration:
        try:
            return self._models[(role, spec.id, spec.version)]
        except KeyError as exc:
            raise ConfigError(f"model not installed: {role}/{spec.id}@{spec.version}") from exc

    def construct(self, role: str, spec: ModelSpec, *, available_observations: frozenset[str]) -> Any:
        entry = self.resolve(role, spec)
        missing = set(entry.required_observations) - available_observations
        if missing:
            raise ConfigError(f"model {entry.id} needs unavailable observations: {sorted(missing)}")
        parameters = spec.parameters
        entry.validate(parameters)
        return entry.factory(parameters)

    def descriptions(self) -> tuple[dict, ...]:
        return tuple({"role": entry.role, "id": entry.id, "version": entry.version,
                      "required_observations": list(entry.required_observations),
                      "output_units": entry.output_units}
                     for _, entry in sorted(self._models.items()))
