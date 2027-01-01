"""Articulated kinematic human surrogate and explicitly idealized grips.

Geometry and motion are synthetic. Three native mocap bodies represent a
two-link shoulder/elbow chain and palm. They supply collision geometry; their
contact forces are not a model of actual human strength or injury. The arm
does not model muscles, fingers, full-body locomotion or wrist orientation.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import acos, ceil, cos, pi, sin
from pathlib import Path
import numpy as np
import mujoco as mj

from hrc_studio.physics import MujocoBackend


HUMAN_SCENE = Path(__file__).resolve().parents[3] / "assets/workcells/assembly_human_v1.xml"
GRIP_OFFSETS = {
    "base": .067, "cover": .064, "left_block": .058, "right_block": .058,
    "tab_1": .0465, "tab_2": .0465, "insert_1": .0465, "insert_2": .0465,
}


def human_workcell_backend():
    return MujocoBackend.from_xml_path(HUMAN_SCENE, reset_keyframe="panda_home")


def _unit(v):
    size = np.linalg.norm(v)
    if size < 1e-12:
        raise ValueError("Zero vector")
    return v / size


def _angle(a, b):
    return acos(float(np.clip(np.dot(_unit(a), _unit(b)), -1, 1)))


def _slerp_direction(a,b,fraction,angle):
    if angle < 1e-9:
        return _unit((1.-fraction)*a+fraction*b)
    return _unit((sin((1.-fraction)*angle)*a+sin(fraction*angle)*b)/sin(angle))


def _quat_to_direction(direction):
    """WXYZ quaternion taking local +Z to the link direction."""
    v = _unit(direction)
    if v[2] < -1.0 + 1e-10:
        return np.array([0., 1., 0., 0.])
    return _unit(np.array([1. + v[2], -v[1], v[0], 0.]))


@dataclass(frozen=True)
class HumanLimits:
    # Provisional synthetic limits, not empirical human ergonomics.
    max_shoulder_elevation_rad: float = 2.75
    max_elbow_flex_rad: float = 2.65
    min_reach_m: float = .12
    max_reach_m: float = .67
    max_point_speed_mps: float = .20
    update_interval_s: float = .02
    clearance_m: float = .001
    grip_position_tolerance_m: float = .007

    def __post_init__(self):
        values = [self.max_shoulder_elevation_rad, self.max_elbow_flex_rad,
                  self.min_reach_m, self.max_reach_m, self.max_point_speed_mps,
                  self.update_interval_s, self.clearance_m, self.grip_position_tolerance_m]
        if (not np.isfinite(values).all() or min(values) <= 0
                or not 0 < self.min_reach_m < self.max_reach_m <= .67 + 1e-9
                or self.max_shoulder_elevation_rad > pi or self.max_elbow_flex_rad > pi
                or self.max_point_speed_mps > .5 or self.update_interval_s > .02):
            raise ValueError("Invalid synthetic human motion limits")


@dataclass(frozen=True)
class HumanIKResult:
    success: bool
    reason: str
    shoulder: tuple[float, float, float]
    elbow: tuple[float, float, float] | None
    wrist: tuple[float, float, float]
    shoulder_elevation_rad: float | None = None
    elbow_flex_rad: float | None = None


@dataclass(frozen=True)
class HumanMotionResult:
    success: bool
    reason: str
    ticks: int
    peak_update_m: float = 0.


class HumanMotion:
    """Trusted motion controller using actual shared native physics.

    A grasp is a solver equality, never an assignment of free-body qpos to a
    live dynamic object. Only kinematic mocap transforms are commanded. A
    short-step geometric prediction checks arm proxies and carried part against
    current scene before each 20 ms update. No swept-certification claim.
    """

    def __init__(self, backend, limits: HumanLimits | None = None, *, missing_parts=()):
        self.backend, self.model, self.data = backend, backend.model, backend.data
        self.limits = limits or HumanLimits()
        self._scratch = mj.MjData(self.model)
        self._human = tuple(self._id(mj.mjtObj.mjOBJ_BODY, n) for n in
                            ("human_upper_arm", "human_forearm", "human_hand"))
        self._mocap = tuple(int(self.model.body_mocapid[i]) for i in self._human)
        if min(self._mocap) < 0:
            raise ValueError("Human motion requires human mocap body assets")
        self._geom = tuple(self._id(mj.mjtObj.mjOBJ_GEOM, n) for n in
                          ("human_upper_geom", "human_forearm_geom", "human_hand_geom"))
        # Explicit missing inventory workcell: absent bodies and their welds
        # must BOTH be absent; no fabricated replacement shape is introduced.
        missing=frozenset(missing_parts)
        if not missing.issubset(GRIP_OFFSETS): raise ValueError("unknown missing part")
        for name in missing:
            if mj.mj_name2id(self.model,mj.mjtObj.mjOBJ_BODY,name)>=0 or mj.mj_name2id(self.model,mj.mjtObj.mjOBJ_EQUALITY,f"human_grasp_{name}")>=0:
                raise ValueError("declared missing part is actually present")
        self._grips = {name: self._id(mj.mjtObj.mjOBJ_EQUALITY, f"human_grasp_{name}") for name in GRIP_OFFSETS if name not in missing}
        self._parts = {name: self._id(mj.mjtObj.mjOBJ_BODY, name) for name in GRIP_OFFSETS if name not in missing}
        self._shoulder = np.array(self.model.body_pos[self._human[0]])
        self._upper = .32
        self._lower = .35
        self.grasp_mode = "ideal_native_weld"
        self._frame = np.zeros(6)
        self._external = tuple(i for i in range(self.model.ngeom)
                               if i not in self._geom and (self.model.geom_contype[i] or self.model.geom_conaffinity[i]))
        self._geom_body = self.model.geom_bodyid
        self._dt = backend.dt_ns / 1e9
        self._update_ticks = max(1, int(round(self.limits.update_interval_s / self._dt)))
        self._speed_factor = 1.

    @property
    def speed_factor(self) -> float:
        return self._speed_factor

    def set_speed_factor(self, factor: float) -> None:
        """Limit the next kinematic pose update to a fraction of nominal travel.

        All physical ticks still occur; the next sampled pose is smaller rather
        than jumping the nominal distance and waiting. Zero is handled by the
        supervisor's cancel path. This is a sampled kinematic surrogate, not
        continuous human velocity or force control.
        """
        if type(factor) not in (int, float) or not np.isfinite(factor) or not 0 < factor <= 1:
            raise ValueError("Speed factor must be finite and in (0, 1]; cancel for stop")
        self._speed_factor = float(factor)

    def _id(self, typ, name):
        i = mj.mj_name2id(self.model, typ, name)
        if i < 0:
            raise ValueError(f"Missing human scene element: {name}")
        return i

    @property
    def held_parts(self) -> tuple[str, ...]:
        return tuple(name for name, gid in self._grips.items() if self.data.eq_active[gid])

    @property
    def wrist(self):
        return np.array(self.data.mocap_pos[self._mocap[2]], copy=True)

    @property
    def elbow(self):
        return np.array(self.data.mocap_pos[self._mocap[1]], copy=True)

    def _candidate(self, target, elbow):
        upper, lower = elbow - self._shoulder, target - elbow
        elevation, flex = _angle(upper, np.array([0., 0., -1.])), _angle(upper, lower)
        if elevation > self.limits.max_shoulder_elevation_rad + 1e-9 or flex > self.limits.max_elbow_flex_rad + 1e-9:
            return None
        return HumanIKResult(True, "reachable", tuple(self._shoulder), tuple(elbow), tuple(target), elevation, flex)

    def _poses(self, target, preferred):
        delta = target - self._shoulder
        distance = np.linalg.norm(delta)
        if distance < self.limits.min_reach_m or distance > self.limits.max_reach_m + 1e-9:
            return
        d = _unit(delta)
        t = (self._upper ** 2 - self._lower ** 2 + distance ** 2) / (2 * distance)
        h2 = self._upper ** 2 - t ** 2
        if h2 < -1e-10:
            return
        h = np.sqrt(max(0., h2))
        normal = preferred - self._shoulder
        normal = normal - d * np.dot(normal, d)
        if np.linalg.norm(normal) < 1e-8:
            normal = np.array([-1., 0., 0.]) - d * np.dot([-1., 0., 0.], d)
        if np.linalg.norm(normal) < 1e-8:
            normal = np.cross(d, [0., 1., 0.])
        normal = _unit(normal)
        cross = np.cross(d, normal)
        for a in [0.] + [x * pi / 12 for i in range(1, 12) for x in (i, -i)] + [pi]:
            e = self._shoulder + t * d + h * (cos(a) * normal + sin(a) * cross)
            p = self._candidate(target, e)
            if p:
                yield p
            if h < 1e-10:
                break

    def _write_pose(self, data, pose):
        e, w = np.array(pose.elbow), np.array(pose.wrist)
        upper, lower, hand = self._mocap
        data.mocap_pos[upper] = self._shoulder
        data.mocap_pos[lower] = e
        data.mocap_pos[hand] = w
        data.mocap_quat[upper] = _quat_to_direction(e - self._shoulder)
        data.mocap_quat[lower] = _quat_to_direction(w - e)
        data.mocap_quat[hand] = [1., 0., 0., 0.]

    def _copy_scene(self):
        d, s = self.data, self._scratch
        s.qpos[:] = d.qpos
        s.qvel[:] = d.qvel
        s.mocap_pos[:] = d.mocap_pos
        s.mocap_quat[:] = d.mocap_quat
        s.eq_active[:] = d.eq_active
        s.ctrl[:] = d.ctrl
        return s

    def _distance(self, data, a, b, limit):
        # broad phase spheres; plane distances are queried directly.
        m = self.model
        if (m.geom_type[a] != mj.mjtGeom.mjGEOM_PLANE and m.geom_type[b] != mj.mjtGeom.mjGEOM_PLANE
                and np.linalg.norm(data.geom_xpos[a]-data.geom_xpos[b]) >
                m.geom_rbound[a]+m.geom_rbound[b]+limit):
            return limit
        return mj.mj_geomDistance(m, data, a, b, limit, self._frame)

    def _clear(self, pose):
        m, d = self.model, self._copy_scene()
        self._write_pose(d, pose)
        # Predict held object's intended constraint pose in scratch only.
        held = self.held_parts
        carried = ()
        if held:
            body = self._parts[held[0]]
            joint = int(m.body_jntadr[body])
            qidx = int(m.jnt_qposadr[joint])
            d.qpos[qidx:qidx+3] = np.array(pose.wrist) - [0, 0, GRIP_OFFSETS[held[0]]]
            d.qpos[qidx+3:qidx+7] = [1., 0., 0., 0.]
            carried = tuple(int(i) for i in np.where(m.geom_bodyid == body)[0])
        mj.mj_forward(m, d)
        c = self.limits.clearance_m
        for a in self._geom:
            for b in self._external:
                if self._distance(d, a, b, c) < c - 1e-9:
                    return False
        for a in carried:
            for b in self._external:
                if b in carried:
                    continue
                # Intended support contact tolerated; penetration beyond 1 mm refused.
                if self._distance(d, a, b, .002) < -.001:
                    return False
        return True

    def solve(self, target_world_xyz, *, preferred_elbow=None, collision_check=True):
        target = np.asarray(target_world_xyz, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("Human target must have three finite world coordinates")
        preferred = self.elbow if preferred_elbow is None else np.asarray(preferred_elbow, dtype=float)
        count = 0
        for pose in self._poses(target, preferred):
            count += 1
            if not collision_check or self._clear(pose):
                return pose
        return HumanIKResult(False, "collision" if count else "reach_or_joint_limits",
                             tuple(self._shoulder), None, tuple(target))

    def _runtime_collision(self):
        """Unexpected penetration involving a moving human proxy."""
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            a,b = int(contact.geom1),int(contact.geom2)
            if (a in self._geom) != (b in self._geom) and contact.dist < -.001:
                return True
        return False

    def move_to(self, target_world_xyz):
        """Blocking convenience wrapper for the incremental motion generator."""
        path = self.iter_move_to(target_world_xyz)
        while True:
            try:
                next(path)
            except StopIteration as done:
                return done.value

    def iter_move_to(self, target_world_xyz, *, shared_clock=False):
        """Straight Cartesian wrist path, bounded sampled changes to every link endpoint.

        Path may refuse even if endpoint has a feasible IK posture. It is not
        a whole-body motion planner. A failed path leaves the arm where last
        accepted, and any retained grip remains explicitly held.
        """
        target = np.asarray(target_world_xyz, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("Human target must have three finite world coordinates")
        start_tick = self.backend.tick
        start = self.wrist
        end = self.solve(target, collision_check=False)
        if not end.success:
            return HumanMotionResult(False, end.reason, 0)
        rate = self.limits.max_point_speed_mps
        interval = self._update_ticks * self._dt
        max_delta = rate*interval
        n = max(1, ceil(np.linalg.norm(target - start) / (max_delta*.75)))
        peak = 0.
        for i in range(1, n+1):
            w = start+(target-start)*(i/n)
            e0 = self.elbow
            pose = self.solve(w, preferred_elbow=e0)
            if not pose.success:
                return HumanMotionResult(False, pose.reason, self.backend.tick-start_tick, peak)
            # Interpolate both link directions, preserving the articulated
            # chain exactly and keeping every endpoint update within the cap.
            # Angle sums bound displacement under spherical interpolation.
            w0 = self.wrist
            u0 = _unit(e0-self._shoulder)
            l0 = _unit(w0-e0)
            u1 = _unit(np.array(pose.elbow)-self._shoulder)
            l1 = _unit(np.array(pose.wrist)-np.array(pose.elbow))
            upper_angle, lower_angle = _angle(u0,u1), _angle(l0,l1)
            bound = self._upper*upper_angle+self._lower*lower_angle
            if bound > .08:
                return HumanMotionResult(False,"posture_discontinuity",self.backend.tick-start_tick,peak)
            increments = max(1, ceil(bound / max_delta))
            for j in range(1,increments+1):
                # Subdivide each original nominal interpolation segment. At
                # factor 1 this visits precisely the previous path samples,
                # while a smaller factor enforces proportionally smaller
                # sample-to-sample displacement. The factor may change at
                # any physical tick and is read again before every command.
                progress = 0.
                while progress < 1.:
                    factor = self._speed_factor
                    progress = min(1., progress+factor)
                    alpha = (j-1+progress)/increments
                    ue = _slerp_direction(u0,u1,alpha,upper_angle)
                    le = _slerp_direction(l0,l1,alpha,lower_angle)
                    e = self._shoulder+self._upper*ue
                    wrist = e+self._lower*le
                    sub = self._candidate(wrist,e)
                    if sub is None or not self._clear(sub):
                        return HumanMotionResult(False,"intermediate_collision_or_limit",self.backend.tick-start_tick,peak)
                    dist = max(float(np.linalg.norm(e-self.elbow)),
                               float(np.linalg.norm(wrist-self.wrist)))
                    if dist > max_delta*factor+1e-8:
                        return HumanMotionResult(False,"update_speed_limit",self.backend.tick-start_tick,peak)
                    self._write_pose(self.data,sub)
                    if shared_clock:
                        # One smaller pose command, then every native tick
                        # is observed before the next command. No advance is
                        # owned by this generator.
                        for _ in range(self._update_ticks):
                            expected_tick = self.backend.tick + 1
                            yield None
                            if self.backend.tick != expected_tick:
                                return HumanMotionResult(False,"shared_clock_mismatch",self.backend.tick-start_tick,peak)
                            if self._runtime_collision():
                                return HumanMotionResult(False,"runtime_collision",self.backend.tick-start_tick,peak)
                    else:
                        snapshot = self.backend.step(self._update_ticks)
                        if self._runtime_collision():
                            return HumanMotionResult(False,"runtime_collision",self.backend.tick-start_tick,peak)
                        yield snapshot
                    peak = max(peak,dist)
        return HumanMotionResult(True, "moved", self.backend.tick-start_tick, peak)

    def grasp_target(self, part):
        body = self._parts[part]
        return np.array(self.data.xpos[body]) + [0., 0., GRIP_OFFSETS[part]]

    def grasp(self, part):
        if part not in self._parts:
            raise ValueError(f"Unknown component {part}")
        if self.held_parts:
            return HumanMotionResult(False, "hand_occupied", 0)
        body = self._parts[part]
        if np.linalg.norm(self.wrist-self.grasp_target(part)) > self.limits.grip_position_tolerance_m:
            return HumanMotionResult(False,"grasp_out_of_proximity",0)
        velocity = np.empty(6)
        mj.mj_objectVelocity(self.model,self.data,mj.mjtObj.mjOBJ_BODY,body,velocity,0)
        if np.linalg.norm(velocity[3:]) > .02 or np.linalg.norm(velocity[:3]) > .1:
            return HumanMotionResult(False,"moving_component",0)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            bodies = (int(self.model.geom_bodyid[c.geom1]),int(self.model.geom_bodyid[c.geom2]))
            if body in bodies:
                other = bodies[1] if bodies[0]==body else bodies[0]
                name = mj.mj_id2name(self.model,mj.mjtObj.mjOBJ_BODY,other) or ""
                if name.startswith("panda_"):
                    return HumanMotionResult(False,"robot_contact",0)
        if abs(float(self.data.xquat[body,0])) < cos(.087266):
            return HumanMotionResult(False,"unsupported_grasp_orientation",0)
        self.data.eq_active[self._grips[part]] = True
        return HumanMotionResult(True, self.grasp_mode, 0)

    def release(self):
        if not self.held_parts:
            return HumanMotionResult(False,"empty_hand",0)
        for part in self.held_parts:
            self.data.eq_active[self._grips[part]] = False
        return HumanMotionResult(True,"released",0)

    def transport(self, target_component_position):
        if len(self.held_parts) != 1:
            return HumanMotionResult(False,"no_unique_grasp",0)
        target = np.asarray(target_component_position, dtype=float)
        return self.move_to(target+[0.,0.,GRIP_OFFSETS[self.held_parts[0]]])

    def iter_transport(self, target_component_position, *, shared_clock=False):
        if len(self.held_parts) != 1:
            return HumanMotionResult(False,"no_unique_grasp",0)
        target = np.asarray(target_component_position,dtype=float)
        result = yield from self.iter_move_to(target+[0.,0.,GRIP_OFFSETS[self.held_parts[0]]], shared_clock=shared_clock)
        return result



