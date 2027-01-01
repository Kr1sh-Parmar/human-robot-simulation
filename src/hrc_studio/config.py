"""Strict, versioned, data-only project configuration.

The package accepts declarative model IDs; an explicitly installed registry must
resolve them separately. Configuration does not import or execute Python code.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
_IDENTIFIER = re.compile(r"[a-z][a-z0-9_.-]{0,63}\Z")
MODEL_ROLES = frozenset({"human_motion", "human_behaviour", "observation", "belief", "allocation", "authority", "predictor", "rl_policy"})


class ConfigError(ValueError):
    """Invalid or unsupported project data."""


def _object(value: Any, where: str) -> dict:
    if not isinstance(value, dict):
        raise ConfigError(f"{where} must be an object")
    if any(not isinstance(key, str) for key in value):
        raise ConfigError(f"{where} keys must be strings")
    return value


def _fields(value: Any, required: set[str], where: str) -> dict:
    result = _object(value, where)
    missing, extra = required - result.keys(), result.keys() - required
    if missing or extra:
        raise ConfigError(f"{where}: missing={sorted(missing)}, unknown={sorted(extra)}")
    return result


def _integer(value: Any, minimum: int, maximum: int, where: str) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ConfigError(f"{where} must be integer in [{minimum}, {maximum}]")
    return value


def _identifier(value: Any, where: str) -> str:
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise ConfigError(f"{where} must be a declarative identifier")
    return value


def _parameters(value: Any, where: str, depth: int = 0) -> Any:
    if depth > 16:
        raise ConfigError(f"{where}: parameter nesting exceeds 16")
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, list):
        return [_parameters(item, where, depth + 1) for item in value]
    if isinstance(value, dict):
        return {key: _parameters(item, where, depth + 1) for key, item in _object(value, where).items()}
    raise ConfigError(f"{where} contains non-JSON or nonfinite data")


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True, slots=True)
class ModelSpec:
    id: str
    version: str
    _parameters_json: str
    @property
    def parameters(self) -> dict:
        return json.loads(self._parameters_json)
    def to_dict(self) -> dict:
        return {"id": self.id, "version": self.version, "parameters": self.parameters}


@dataclass(frozen=True, slots=True)
class ProjectConfig:
    name: str
    seed: int
    backend: str
    timestep_ns: int
    max_steps: int
    scene_id: str
    _scene_json: str
    models: tuple[tuple[str, ModelSpec], ...]

    @property
    def scene_parameters(self) -> dict:
        return json.loads(self._scene_json)

    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION, "name": self.name, "seed": self.seed,
            "physics": {"backend": self.backend, "timestep_ns": self.timestep_ns, "max_steps": self.max_steps},
            "scene": {"id": self.scene_id, "parameters": self.scene_parameters},
            "models": {role: spec.to_dict() for role, spec in self.models},
        }

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(_canonical(self.to_dict()).encode("utf-8")).hexdigest()


def _migrate(raw: Any) -> dict:
    raw = _object(raw, "project")
    version = raw.get("schema_version")
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ConfigError(f"unsupported schema_version {version!r}; supported: {SCHEMA_VERSION}")
    return raw


def parse_config(raw: Any) -> ProjectConfig:
    raw = _fields(_migrate(raw), {"schema_version", "name", "seed", "physics", "scene", "models"}, "project")
    name = raw["name"]
    if not isinstance(name, str) or not name.strip() or len(name) > 128:
        raise ConfigError("name must have 1–128 characters")
    physics = _fields(raw["physics"], {"backend", "timestep_ns", "max_steps"}, "physics")
    scene = _fields(raw["scene"], {"id", "parameters"}, "scene")
    params = _canonical(_parameters(_object(scene["parameters"], "scene.parameters"), "scene.parameters"))
    selections = []
    for role, selection in sorted(_object(raw["models"], "models").items()):
        if role not in MODEL_ROLES:
            raise ConfigError(f"unknown model role {role}")
        spec = _fields(selection, {"id", "version", "parameters"}, f"models.{role}")
        v = spec["version"]
        if not isinstance(v, str) or not v.strip() or len(v) > 64:
            raise ConfigError(f"models.{role}.version must be a nonempty version string")
        selections.append((role, ModelSpec(_identifier(spec["id"], role), v, _canonical(_parameters(_object(spec["parameters"], role), role)))))
    return ProjectConfig(name, _integer(raw["seed"], 0, 2**64-1, "seed"),
        _identifier(physics["backend"], "physics.backend"),
        _integer(physics["timestep_ns"], 1000, 100_000_000, "timestep_ns"),
        _integer(physics["max_steps"], 1, 100_000_000, "max_steps"),
        _identifier(scene["id"], "scene.id"), params, tuple(selections))


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict:
    obj: dict = {}
    for key, value in pairs:
        if key in obj:
            raise ConfigError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def load_config(path: str | Path) -> ProjectConfig:
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
        raw = json.loads(text, object_pairs_hook=_no_duplicates)
        return parse_config(raw)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ConfigError(str(exc)) from exc


def save_config(config: ProjectConfig, path: str | Path) -> None:
    # Atomic replacement on the same filesystem. Validate dataclass input too.
    import os
    import tempfile
    destination = Path(path)
    payload = json.dumps(parse_config(config.to_dict()).to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    handle = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False) as f:
            handle = f.name
            f.write(payload)
        os.replace(handle, destination)
    finally:
        if handle is not None and os.path.exists(handle):
            os.unlink(handle)
