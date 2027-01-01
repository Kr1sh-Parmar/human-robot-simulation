"""Fixed-step MuJoCo adapter and immutable endpoint snapshots."""
from __future__ import annotations

import math
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Iterable
from uuid import uuid4

from hrc_studio.core.contracts import BodyState, ContactState, JointState, PhysicsSnapshot


class PhysicsDependencyError(RuntimeError):
    """Required native simulation dependencies could not be imported."""


class PhysicsStateError(RuntimeError):
    """Native engine state is invalid or was modified outside its clock."""


def _runtime():
    try:
        import mujoco
        import numpy
    except (ImportError, OSError) as exc:
        raise PhysicsDependencyError(
            "MuJoCo physics requires the project's native mujoco and numpy "
            "dependencies. Install the pinned runtime before simulation; "
            "no alternative simulated output was generated."
        ) from exc
    return mujoco, numpy


def _values(values) -> tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if any(not math.isfinite(value) for value in result):
        raise PhysicsStateError("MuJoCo produced non-finite state data")
    return result


@dataclass(frozen=True)
class MujocoCheckpoint:
    """Full integration state for restoring on the originating backend only.

    Native checkpoints are not a cross-platform/version serialization guarantee.
    """
    backend_id: str
    tick: int
    integration_state: tuple[float, ...]


class MujocoBackend:
    """Trusted fixed-timestep MuJoCo engine adapter.

    Model and data are exposed to trusted renderer/controller code. Decision
    policies must receive restricted observations, never native data. Call
    step on one thread; viewer access needs application-level synchronization.
    """

    def __init__(self, model, *, reset_keyframe: str | None = None):
        mj, np = _runtime()
        if not isinstance(model, mj.MjModel):
            raise TypeError("model must be a compiled MuJoCo MjModel")
        if getattr(model, "nflex", 0):
            raise ValueError("Current rigid-body adapter does not support flex contacts")
        self._mj = mj
        self._np = np
        self._model = model
        self._data = mj.MjData(model)
        seconds = float(model.opt.timestep)
        if not math.isfinite(seconds) or seconds <= 0.0:
            raise ValueError("MuJoCo timestep must be positive and finite")
        nanoseconds = round(seconds * 1_000_000_000)
        if nanoseconds <= 0 or not math.isclose(
            seconds, nanoseconds / 1_000_000_000, rel_tol=0.0, abs_tol=1e-15
        ):
            raise ValueError("timestep must be representable as integer nanoseconds")
        self._dt_ns = nanoseconds
        self._tick = 0
        self._backend_id = uuid4().hex
        self._broken = False
        self._keyframe_id = None
        if reset_keyframe is not None:
            index = mj.mj_name2id(model, mj.mjtObj.mjOBJ_KEY, reset_keyframe)
            if index < 0:
                raise ValueError(f"Unknown MuJoCo keyframe {reset_keyframe!r}")
            self._keyframe_id = index
        self._body_names = self._names(mj.mjtObj.mjOBJ_BODY, model.nbody, "body")
        self._joint_names = self._names(mj.mjtObj.mjOBJ_JOINT, model.njnt, "joint")
        self.reset()

    @classmethod
    def from_xml_path(
        cls, path: str | Path, *, reset_keyframe: str | None = None
    ) -> MujocoBackend:
        mj, _ = _runtime()
        return cls(mj.MjModel.from_xml_path(str(Path(path).resolve(strict=True))),
                   reset_keyframe=reset_keyframe)

    @classmethod
    def from_xml_string(
        cls, xml: str, *, reset_keyframe: str | None = None,
        assets: dict[str, bytes] | None = None
    ) -> MujocoBackend:
        mj, _ = _runtime()
        model = (mj.MjModel.from_xml_string(xml, assets=assets) if assets is not None
                 else mj.MjModel.from_xml_string(xml))
        return cls(model, reset_keyframe=reset_keyframe)

    def _names(self, kind, count: int, prefix: str) -> tuple[str, ...]:
        names = [self._mj.mj_id2name(self._model, kind, i) for i in range(count)]
        used = {name for name in names if name is not None}
        for i, name in enumerate(names):
            if name is None:
                candidate = f"__unnamed_{prefix}_{i}"
                while candidate in used:
                    candidate += "_"
                names[i] = candidate
                used.add(candidate)
        return tuple(names)

    @property
    def model(self):
        """Trusted native model; parameters must not be edited at runtime."""
        return self._model

    @property
    def data(self):
        """Trusted native data, exposed for read-only rendering and inspection."""
        return self._data

    @property
    def dt_ns(self) -> int:
        return self._dt_ns

    @property
    def tick(self) -> int:
        return self._tick

    @property
    def time_ns(self) -> int:
        return self._tick * self._dt_ns

    def _time_s(self) -> float:
        return self.time_ns / 1_000_000_000

    def _assert_clock(self) -> None:
        if self._broken:
            raise PhysicsStateError("Native step failed; reset or restore a valid checkpoint")
        if not math.isclose(float(self._model.opt.timestep),
                            self._dt_ns / 1_000_000_000, abs_tol=1e-15, rel_tol=0.0):
            raise PhysicsStateError("Native timestep changed outside adapter")
        if not math.isclose(float(self._data.time), self._time_s(),
                            abs_tol=1e-12, rel_tol=0.0):
            raise PhysicsStateError("Native time changed outside adapter")

    def _finite_state(self) -> None:
        for array in (self._data.qpos, self._data.qvel, self._data.act, self._data.ctrl):
            if not self._np.isfinite(array).all():
                raise PhysicsStateError("Non-finite physical or control state")

    def reset(self) -> PhysicsSnapshot:
        if not math.isclose(float(self._model.opt.timestep),
                            self._dt_ns / 1_000_000_000, abs_tol=1e-15, rel_tol=0.0):
            raise PhysicsStateError("Native timestep changed outside adapter")
        if self._keyframe_id is None:
            self._mj.mj_resetData(self._model, self._data)
        else:
            self._mj.mj_resetDataKeyframe(self._model, self._data, self._keyframe_id)
        if abs(float(self._data.time)) > 1e-12:
            self._broken = True
            raise ValueError("Reset keyframe must have time zero")
        self._tick = 0
        self._broken = False
        self._mj.mj_forward(self._model, self._data)
        self._finite_state()
        return self.snapshot()

    def set_controls(self, values: Iterable[float]) -> None:
        """Set commands in model actuator order, rejecting invalid limits."""
        self._assert_clock()
        target = self._np.asarray(tuple(values), dtype=float)
        if target.shape != (self._model.nu,) or not self._np.isfinite(target).all():
            raise ValueError(f"Expected {self._model.nu} finite actuator commands")
        limited = self._model.actuator_ctrllimited.astype(bool)
        bounds = self._model.actuator_ctrlrange
        if ((target[limited] < bounds[limited, 0]) |
            (target[limited] > bounds[limited, 1])).any():
            raise ValueError("Actuator command outside declared control limits")
        self._data.ctrl[:] = target

    def _bad_warnings(self) -> tuple[int, ...]:
        indices = (self._mj.mjtWarning.mjWARN_BADQPOS,
                   self._mj.mjtWarning.mjWARN_BADQVEL,
                   self._mj.mjtWarning.mjWARN_BADQACC,
                   self._mj.mjtWarning.mjWARN_BADCTRL)
        return tuple(int(self._data.warning[index].number) for index in indices)

    def step(self, steps: int = 1) -> PhysicsSnapshot:
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer")
        self._assert_clock()
        self._finite_state()
        for _ in range(steps):
            warnings = self._bad_warnings()
            try:
                self._mj.mj_step(self._model, self._data)
                expected_time = (self._tick + 1) * self._dt_ns / 1_000_000_000
                if not math.isclose(float(self._data.time), expected_time,
                                    rel_tol=0.0, abs_tol=max(1e-12, abs(expected_time) * 1e-14)):
                    raise PhysicsStateError("Unexpected native clock change during step")
                self._tick += 1
                self._data.time = self._time_s()
                # mj_step integrates position after computing derived state;
                # forward refreshes transforms/contact forces at the endpoint.
                self._mj.mj_forward(self._model, self._data)
                if self._bad_warnings() != warnings:
                    raise PhysicsStateError("MuJoCo reported an unstable physical/control state")
                self._finite_state()
            except Exception:
                self._broken = True
                raise
        return self.snapshot()

    def snapshot(self) -> PhysicsSnapshot:
        self._assert_clock()
        self._finite_state()
        m, d, mj = self._model, self._data, self._mj
        joints = []
        for i, name in enumerate(self._joint_names):
            q0 = int(m.jnt_qposadr[i])
            v0 = int(m.jnt_dofadr[i])
            q1 = int(m.jnt_qposadr[i + 1]) if i + 1 < m.njnt else m.nq
            v1 = int(m.jnt_dofadr[i + 1]) if i + 1 < m.njnt else m.nv
            joints.append(JointState(name, _values(d.qpos[q0:q1]), _values(d.qvel[v0:v1])))
        bodies = []
        velocity = self._np.empty(6)
        for i, name in enumerate(self._body_names):
            # XBODY is the body frame rather than the inertial frame.
            mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_XBODY, i, velocity, 0)
            bodies.append(BodyState(name, _values(d.xpos[i]), _values(d.xquat[i]),
                                    _values(velocity[3:]), _values(velocity[:3])))
        contacts = []
        wrench = self._np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 < 0 or c.geom2 < 0:
                raise PhysicsStateError("Unsupported non-rigid contact")
            body_a = self._body_names[int(m.geom_bodyid[c.geom1])]
            body_b = self._body_names[int(m.geom_bodyid[c.geom2])]
            normal_force = None
            if c.efc_address >= 0:
                mj.mj_contactForce(m, d, i, wrench)
                normal_force = _values(wrench)[0]
            contacts.append(ContactState(body_a, body_b, float(c.dist),
                                         _values(c.pos), normal_force))
        return PhysicsSnapshot(self._tick, self.time_ns, tuple(joints),
                               tuple(bodies), tuple(contacts))

    def checkpoint(self) -> MujocoCheckpoint:
        """Capture integration state including controls and warmstart."""
        self._assert_clock()
        state_type = self._mj.mjtState.mjSTATE_INTEGRATION
        array = self._np.empty(self._mj.mj_stateSize(self._model, state_type))
        self._mj.mj_getState(self._model, self._data, array, state_type)
        return MujocoCheckpoint(self._backend_id, self._tick, _values(array))

    def restore(self, checkpoint: MujocoCheckpoint) -> PhysicsSnapshot:
        """Restore same-instance integration state and derived quantities."""
        if not isinstance(checkpoint, MujocoCheckpoint) or checkpoint.backend_id != self._backend_id:
            raise ValueError("Checkpoint belongs to another backend")
        if isinstance(checkpoint.tick, bool) or not isinstance(checkpoint.tick, int) or checkpoint.tick < 0:
            raise ValueError("Invalid checkpoint tick")
        state_type = self._mj.mjtState.mjSTATE_INTEGRATION
        array = self._np.asarray(checkpoint.integration_state, dtype=float)
        if array.shape != (self._mj.mj_stateSize(self._model, state_type),) or not self._np.isfinite(array).all():
            raise ValueError("Invalid checkpoint integration state")
        if not math.isclose(float(array[0]), checkpoint.tick * self._dt_ns / 1_000_000_000,
                            abs_tol=1e-12, rel_tol=0.0):
            raise ValueError("Checkpoint time is inconsistent with tick")
        self._mj.mj_setState(self._model, self._data, array, state_type)
        self._tick = checkpoint.tick
        self._broken = False
        self._assert_clock()
        self._mj.mj_forward(self._model, self._data)
        self._finite_state()
        return self.snapshot()


def calibration_backend() -> MujocoBackend:
    """Original metric-scale gravity/contact calibration scene."""
    xml = files("hrc_studio.physics").joinpath("assets", "drop_box.xml").read_text(encoding="utf-8-sig")
    return MujocoBackend.from_xml_string(xml)
