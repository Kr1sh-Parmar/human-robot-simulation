"""Shared real-physics session for command line and native desktop."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from typing import Protocol
from .config import ConfigError, ProjectConfig


class PhysicsSession:
    def __init__(self, config: ProjectConfig):
        if config.backend != "mujoco":
            raise ConfigError(f"unavailable physics backend: {config.backend}")
        if config.scene_parameters:
            raise ConfigError("scene parameter editing is not wired in this build")
        if config.models:
            raise ConfigError("no behavioural or decision model is wired to the physics foundation yet")
        from .physics import calibration_backend, MujocoBackend
        self.config = config
        self.controller = None
        if config.scene_id == "foundation":
            self.backend = calibration_backend()
        elif config.scene_id in {"assembly_v1", "assembly_obstacle_v1", "assembly_human_v1", "assembly_cover_demo"}:
            asset_id = "assembly_v1" if config.scene_id == "assembly_cover_demo" else config.scene_id
            asset = Path(__file__).resolve().parents[2] / "assets" / "workcells" / (asset_id + ".xml")
            if not asset.is_file():
                raise ConfigError("workcell assets missing; use the complete Studio workspace")
            self.backend = MujocoBackend.from_xml_path(asset, reset_keyframe="panda_home")
        else:
            raise ConfigError(f"unavailable physical scene: {config.scene_id}")
        if self.backend.dt_ns != config.timestep_ns:
            raise ConfigError("scene requires the asset's fixed timestep")
        self._reset_controller()

    def _reset_controller(self):
        if self.config.scene_id == "assembly_cover_demo":
            from .robot.manipulation import PickPlaceController
            self.controller = PickPlaceController(self.backend, seed=self.config.seed)

    @property
    def tick(self) -> int:
        return self.backend.tick

    @property
    def time_s(self) -> float:
        return self.tick * self.config.timestep_ns / 1_000_000_000

    @property
    def finished(self) -> bool:
        return self.tick >= self.config.max_steps or (
            self.controller is not None and self.controller.status.terminal)

    def advance(self, steps: int = 1) -> dict:
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be a positive integer")
        count = min(steps, self.config.max_steps - self.tick)
        if self.controller is not None:
            target = self.tick + count
            no_progress = 0
            while self.tick < target and not self.controller.status.terminal:
                before = self.tick
                status = self.controller.step()
                delta = self.tick - before
                if delta not in (0, 1):
                    raise RuntimeError("manipulation advanced more than one physics tick")
                no_progress = no_progress + 1 if delta == 0 else 0
                if no_progress > 8 and not status.terminal:
                    raise RuntimeError("manipulation transition failed to advance")
            if self.tick >= self.config.max_steps and not self.controller.status.terminal:
                self.controller.cancel()
        elif count:
            self.backend.step(count)
        return self.record()

    def reset(self) -> dict:
        self.backend.reset()
        self._reset_controller()
        return self.record()

    def record(self) -> dict:
        data = self.backend.data
        state = {
            "tick": self.tick, "time_s": self.time_s,
            "physics_time_s": float(data.time),
            "qpos": data.qpos.tolist(), "qvel": data.qvel.tolist(),
            "body_positions": data.xpos.tolist(), "contacts": int(data.ncon),
        }
        if self.controller is not None:
            state = {"manipulation": asdict(self.controller.status), **state}
        state["state_sha256"] = hashlib.sha256(
            json.dumps(state, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        return state


# Public contract shared by the CLI and native desktop. Scene implementations
# own their physics state and must consume exactly one authoritative clock.
class StudioSession(Protocol):
    config: ProjectConfig
    backend: object

    @property
    def tick(self) -> int: ...
    @property
    def time_s(self) -> float: ...
    @property
    def finished(self) -> bool: ...

    def advance(self, steps: int = 1) -> dict: ...
    def reset(self) -> dict: ...
    def record(self) -> dict: ...


def create_session(config: ProjectConfig) -> StudioSession:
    """Construct the session that owns the selected physical scene.

    Import collaboration lazily so existing foundation and manipulation presets
    remain runnable independently.
    """
    if config.scene_id == "assembly_collaboration_demo":
        from .collaboration import CollaborationSession
        return CollaborationSession(config)
    return PhysicsSession(config)
