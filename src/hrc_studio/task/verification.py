"""Physical task postconditions evaluated from the trusted engine snapshot.

An explicit held-part list is required from both live motion controllers: a
kinematic attachment may not produce gripper contacts. No policy sees this
private verifier directly.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from ..core.contracts import PhysicsSnapshot, Vec3, require_number, require_name

Quat = tuple[float, float, float, float]
IDENTITY: Quat = (1., 0., 0., 0.)


def _qmul(a: Quat, b: Quat) -> Quat:
    w,x,y,z = a
    W,X,Y,Z = b
    return (w*W-x*X-y*Y-z*Z, w*X+x*W+y*Z-z*Y,
            w*Y-x*Z+y*W+z*X, w*Z+x*Y-y*X+z*W)


def _conjugate(q: Quat) -> Quat:
    return (q[0], -q[1], -q[2], -q[3])


def _rotation(q: Quat, p: Vec3) -> Vec3:
    return _qmul(_qmul(q,(0.,*p)),_conjugate(q))[1:]


def _orientation_error(a: Quat, b: Quat) -> float:
    norm_a, norm_b = math.hypot(*a), math.hypot(*b)
    cosine = abs(sum(x*y for x,y in zip(a,b)) / (norm_a * norm_b))
    return 2 * math.acos(min(1., cosine))


@dataclass(frozen=True, slots=True)
class Placement:
    part: str
    reference: str
    offset_m: Vec3
    required_supports: tuple[str, ...]
    rotation_wxyz: Quat = IDENTITY
    position_tolerance_m: float = .010
    rotation_tolerance_rad: float = math.radians(5.)
    linear_speed_max_mps: float = .02
    angular_speed_max_radps: float = .1
    penetration_max_m: float = .002

    def __post_init__(self):
        require_name(self.part, "part")
        require_name(self.reference, "reference")
        for key, size in (("offset_m",3),("rotation_wxyz",4)):
            values = tuple(getattr(self,key))
            if len(values) != size:
                raise ValueError(f"invalid {key}")
            for v in values:
                require_number(v,key)
            object.__setattr__(self,key,tuple(float(v) for v in values))
        if abs(math.hypot(*self.rotation_wxyz)-1.) > 1e-9:
            raise ValueError("relative orientation must be unit quaternion")
        supports = tuple(self.required_supports)
        if not supports or len(set(supports)) != len(supports) or self.part in supports:
            raise ValueError("invalid required support bodies")
        for name in supports:
            require_name(name,"support")
        object.__setattr__(self,"required_supports",supports)
        if self.reference == self.part:
            raise ValueError("target reference must differ from part")
        for key in ("position_tolerance_m","rotation_tolerance_rad","linear_speed_max_mps",
                    "angular_speed_max_radps","penetration_max_m"):
            value = getattr(self,key)
            require_number(value,key)
            if value <= 0:
                raise ValueError(f"{key} must be positive")


@dataclass(frozen=True, slots=True)
class PhysicalCheck:
    passed: bool
    reasons: tuple[str, ...]


def _agent_contact(snapshot, part):
    for contact in snapshot.contacts:
        if part not in (contact.body_a, contact.body_b):
            continue
        other = contact.body_b if contact.body_a == part else contact.body_a
        if other.startswith(("panda_", "human_", "worker_")) and contact.distance_m <= 0.:
            return True
    return False


def _support_contacts(snapshot, part):
    return {
        c.body_b if c.body_a == part else c.body_a
        for c in snapshot.contacts
        if part in (c.body_a,c.body_b) and c.distance_m <= .001
        and c.normal_force_n is not None and c.normal_force_n > 1e-8
    }


def verify_placement(target: Placement, snapshot: PhysicsSnapshot, *,
                     held_parts: frozenset[str]) -> PhysicalCheck:
    if type(snapshot) is not PhysicsSnapshot:
        raise ValueError("trusted PhysicsSnapshot required")
    bodies = {body.body_id:body for body in snapshot.body_states}
    if target.part not in bodies or target.reference not in bodies:
        return PhysicalCheck(False,(f"{target.part}: missing body/reference",))
    part, reference = bodies[target.part], bodies[target.reference]
    position = tuple(a+b for a,b in zip(reference.position_m,_rotation(reference.orientation_wxyz,target.offset_m)))
    rotation = _qmul(reference.orientation_wxyz,target.rotation_wxyz)
    errors = []
    def reject(message):
        errors.append(f"{target.part}: {message}")
    if math.dist(part.position_m, position) > target.position_tolerance_m:
        reject("position outside target")
    if _orientation_error(part.orientation_wxyz,rotation) > target.rotation_tolerance_rad:
        reject("orientation outside target")
    if math.hypot(*part.linear_velocity_mps) > target.linear_speed_max_mps:
        reject("linear speed exceeds settling limit")
    if math.hypot(*part.angular_velocity_radps) > target.angular_speed_max_radps:
        reject("angular speed exceeds settling limit")
    if target.part in held_parts or _agent_contact(snapshot,target.part):
        reject("part held or in agent contact")
    support = _support_contacts(snapshot,target.part)
    if not set(target.required_supports).issubset(support):
        reject("required support force missing")
    if any(c.distance_m < -target.penetration_max_m and
           target.part in (c.body_a,c.body_b) for c in snapshot.contacts):
        reject("excess penetration")
    return PhysicalCheck(not errors,tuple(errors))


def verify_placements(targets: tuple[Placement, ...], snapshot: PhysicsSnapshot, *,
                      held_parts: frozenset[str]) -> PhysicalCheck:
    reasons = tuple(reason for target in targets
                    for reason in verify_placement(target,snapshot,held_parts=held_parts).reasons)
    return PhysicalCheck(not reasons,reasons)


def safe_rest(part_id: str, snapshot: PhysicsSnapshot, *, held_parts: frozenset[str]) -> bool:
    """Conservative lock-release predicate for failed attempts.

    Requires stable positive support from another non-agent body; does not
    establish recovery to nominal task source or robot path clearance.
    """
    part = next((b for b in snapshot.body_states if b.body_id == part_id),None)
    supports = _support_contacts(snapshot,part_id)
    return bool(part and part_id not in held_parts and not _agent_contact(snapshot,part_id)
                and math.hypot(*part.linear_velocity_mps) <= .02
                and math.hypot(*part.angular_velocity_radps) <= .1
                and any(not b.startswith(("panda_","human_","worker_")) for b in supports)
                and not any(c.distance_m < -.002 and part_id in (c.body_a,c.body_b)
                            for c in snapshot.contacts))
