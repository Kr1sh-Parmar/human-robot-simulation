"""Bounded deterministic inverse kinematics for the Panda FER.

All goals are Cartesian TCP (or explicitly named flange/hand) poses. IK does
not imply collision-free path execution: callers can screen endpoint candidates
with a feasibility predicate, and must independently check every motion.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np

from .panda import FER_LIMITS, forward_kinematics

LOWER = np.array([limit.lower_rad for limit in FER_LIMITS])
UPPER = np.array([limit.upper_rad for limit in FER_LIMITS])
HOME = np.array([0., 0., 0., -math.pi / 2, 0., math.pi / 2, -math.pi / 4])
_FRAMES = {"flange", "hand", "tcp"}
# Conservative reach bound: sum of links and hand translation, not a calibrated
# reach envelope. Can prove extreme targets unreachable without optimization.
_MAX_DISTANCE = (0.333 + 0.316 + 2 * 0.0825 + 0.384 + 0.088 + 0.107 + 0.1034)


@dataclass(frozen=True, slots=True)
class IKResult:
    success: bool
    q: tuple[float, ...] | None
    position_error_m: float
    orientation_error_rad: float | None
    iterations: int
    reason: str


def _rotation(rotation: Iterable[Iterable[float]], name: str) -> np.ndarray:
    result = np.asarray(rotation, dtype=float)
    if (result.shape != (3, 3) or not np.isfinite(result).all()
        or not np.allclose(result.T @ result, np.eye(3), atol=1e-6, rtol=0)
        or not np.isclose(np.linalg.det(result), 1., atol=1e-6, rtol=0)):
        raise ValueError(f"{name} must be a proper 3x3 rotation matrix")
    return result


def _rotation_log(rotation: np.ndarray) -> np.ndarray:
    """Principal SO(3) logarithm, including a stable near-pi branch."""
    skew = np.array([
        rotation[2, 1] - rotation[1, 2],
        rotation[0, 2] - rotation[2, 0],
        rotation[1, 0] - rotation[0, 1],
    ]) * 0.5
    sn = np.linalg.norm(skew)
    cs = float(np.clip((np.trace(rotation) - 1.) / 2., -1., 1.))
    angle = math.atan2(float(sn), cs)
    if angle < 1e-8:
        return skew
    if math.pi - angle < 1e-5:
        # Axis is the eigenvector of the symmetric rotation with eigenvalue +1.
        _, vectors = np.linalg.eigh((rotation + rotation.T) / 2.)
        axis = vectors[:, -1]
        if np.dot(axis, skew) < 0:
            axis = -axis
        return axis * angle
    return skew * (angle / sn)


def _error(q, target_position, target_orientation, frame, orientation_weight):
    frames = forward_kinematics(q)
    current = frames[frame]
    position = target_position - current[:3, 3]
    orient = None if target_orientation is None else _rotation_log(target_orientation @ current[:3, :3].T)
    residual = position if orient is None else np.concatenate((position, orientation_weight * orient))
    return frames, residual, float(np.linalg.norm(position)), None if orient is None else float(np.linalg.norm(orient))


def _jacobian(frames, frame, orientation_weight, orient):
    endpoint = frames[frame][:3, 3]
    jacobian = np.empty((6 if orient else 3, 7))
    for i in range(7):
        joint = frames[f"link{i + 1}"]
        axis = joint[:3, 2]
        jacobian[:3, i] = np.cross(axis, endpoint - joint[:3, 3])
        if orient:
            jacobian[3:, i] = orientation_weight * axis
    return jacobian


def solve_ik(
    target_position: Iterable[float],
    target_orientation: Iterable[Iterable[float]] | None = None,
    *,
    initial_q: Iterable[float] | None = None,
    base_transform: Iterable[Iterable[float]] | None = None,
    frame: str = "tcp",
    position_tolerance: float = 0.003,
    orientation_tolerance: float = 0.05,
    seed: int = 0,
    restarts: int = 10,
    max_iterations: int = 120,
    joint_margin_rad: float = 0.,
    feasibility: Callable[[tuple[float, ...]], bool] | None = None,
) -> IKResult:
    """Return the first bounded pose satisfying tolerances and feasibility.

    If base_transform is specified, the target pose is in world coordinates
    and transformed into robot base coordinates. If orientation is None only
    Cartesian position is constrained. joint_margin_rad allows conservative
    optimization away from physical stops; measured seeds inside the actual
    FER limits are accepted and clipped only for the numerical search.
    No physics state is touched. A failed
    result has q=None; best residuals are diagnostic, not a usable command.
    """
    point = np.asarray(tuple(target_position), dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("target position must contain three finite coordinates")
    rotation = None if target_orientation is None else _rotation(target_orientation, "target orientation")
    if (not isinstance(joint_margin_rad, (float, int)) or isinstance(joint_margin_rad, bool)
        or not math.isfinite(joint_margin_rad) or joint_margin_rad < 0.
        or 2. * joint_margin_rad >= float(np.min(UPPER - LOWER))):
        raise ValueError("joint_margin_rad must be a finite nonnegative margin smaller than half every joint span")
    lower = LOWER + joint_margin_rad
    upper = UPPER - joint_margin_rad
    if frame not in _FRAMES:
        raise ValueError("frame must be flange, hand or tcp")
    if not (math.isfinite(position_tolerance) and position_tolerance > 0. and
            math.isfinite(orientation_tolerance) and orientation_tolerance > 0.):
        raise ValueError("tolerances must be finite and positive")
    if (type(seed) is not int or seed < 0 or type(restarts) is not int or restarts < 1
        or type(max_iterations) is not int or max_iterations < 1):
        raise ValueError("seed must be nonnegative; restarts and max_iterations must be positive integers")
    if base_transform is not None:
        transform = np.asarray(base_transform, dtype=float)
        if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0., 0., 0., 1.], atol=1e-8, rtol=0)):
            raise ValueError("base transform must be a finite 4x4 rigid transform")
        base_rotation = _rotation(transform[:3, :3], "base rotation")
        point = base_rotation.T @ (point - transform[:3, 3])
        if rotation is not None:
            rotation = base_rotation.T @ rotation
    first = HOME.copy() if initial_q is None else np.asarray(tuple(initial_q), dtype=float)
    if (first.shape != (7,) or not np.isfinite(first).all()
        or np.any(first < LOWER) or np.any(first > UPPER)):
        raise ValueError("initial_q must lie inside all seven FER joint limits")
    if np.linalg.norm(point) > _MAX_DISTANCE + position_tolerance:
        return IKResult(False, None, float(np.linalg.norm(point) - _MAX_DISTANCE),
                        None, 0, "outside_conservative_reach_bound")

    first = np.clip(first, lower, upper)
    rng = np.random.default_rng(seed)
    orientation_weight = 0.18  # metric scale (metres/radian) for optimization only
    best = (math.inf, math.inf, None)
    iterations = 0
    rejected = False
    for attempt in range(restarts):
        if attempt == 0:
            q = first.copy()
        elif attempt == 1 and not np.array_equal(first, HOME):
            q = np.clip(HOME, lower, upper)
        elif attempt % 3 == 2:
            q = np.clip(first + rng.normal(0., 0.6, 7), lower, upper)
        else:
            inset = np.minimum(0.02, (upper - lower) / 4.)
            q = rng.uniform(lower + inset, upper - inset)
        for _ in range(max_iterations):
            iterations += 1
            frames, residual, pos, ori = _error(q, point, rotation, frame, orientation_weight)
            loss = float(np.linalg.norm(residual))
            if loss < best[0]:
                best = (loss, pos, ori)
            if pos <= position_tolerance and (ori is None or ori <= orientation_tolerance):
                candidate = tuple(map(float, q))
                if feasibility is None or feasibility(candidate):
                    return IKResult(True, candidate, pos, ori, iterations, "converged")
                rejected = True
                break  # change nullspace posture by making a new seeded restart
            jac = _jacobian(frames, frame, orientation_weight, rotation is not None)
            accepted = False
            # Adaptive damped least-squares and bounded active-set solve.
            # Remove saturated columns only if proposal moves further outside.
            for ridge in (0.0025, 0.01, 0.04, 0.12):
                active = np.ones(7, dtype=bool)
                dq = np.zeros(7)
                for _pass in range(8):
                    if not active.any():
                        break
                    small = jac[:, active]
                    dq[:] = 0.
                    dq[active] = small.T @ np.linalg.solve(
                        small @ small.T + ridge * ridge * np.eye(len(residual)), residual)
                    bad = ((q <= lower + 1e-10) & (dq < 0)) | ((q >= upper - 1e-10) & (dq > 0))
                    if not bad.any():
                        break
                    active[bad] = False
                magnitude = np.max(np.abs(dq))
                if magnitude <= 1e-12:
                    continue
                dq *= min(1., 0.30 / magnitude)
                for alpha in (1., 0.5, 0.25, 0.125, 0.0625):
                    trial = np.clip(q + alpha * dq, lower, upper)
                    _, nxt, _, _ = _error(trial, point, rotation, frame, orientation_weight)
                    if float(np.linalg.norm(nxt)) < loss - 1e-11:
                        q = trial
                        accepted = True
                        break
                if accepted:
                    break
            if not accepted:
                break
    return IKResult(False, None, best[1], best[2], iterations,
                    "endpoint_rejected_by_feasibility" if rejected else "no_pose_within_tolerances")


