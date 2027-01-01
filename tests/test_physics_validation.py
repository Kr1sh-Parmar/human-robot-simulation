"""Independent reference checks for P02-P06 from validation/acceptance.md.

Fixtures are intentionally simple and separate from scene/adapter implementation.
Euler is the production adapter's current integration scheme. Slide rotation is
constrained explicitly, because the Coulomb oracle assumes pure translation.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

DT = (0.002, 0.001, 0.0005)
G = 9.81
MU = 0.30
MASS = 0.1


def _model(dt, body, extras="", *, floor=True):
    floor_geom = (
        '<geom name="floor" type="plane" size="3 3 0.05" friction="0.3 0.005 0.0001"/>'
        if floor else ""
    )
    m = mujoco.MjModel.from_xml_string(f"""
    <mujoco model="analytical_fixture">
      <option timestep="{dt}" gravity="0 0 -{G}" integrator="Euler"
              cone="elliptic" solver="Newton" tolerance="1e-12" iterations="100"/>
      <worldbody>{floor_geom}{extras}{body}</worldbody>
    </mujoco>
    """)
    return m, mujoco.MjData(m)


def _steps(m, d, seconds):
    count = round(seconds / m.opt.timestep)
    assert math.isclose(count * m.opt.timestep, seconds, abs_tol=1e-12)
    for _ in range(count):
        mujoco.mj_step(m, d)
        assert np.isfinite(d.qpos).all()
        assert np.isfinite(d.qvel).all()


def free_fall(dt):
    m, d = _model(dt, """<body pos="0 0 1">
      <freejoint/><geom type="sphere" size="0.05" mass="0.1"/>
    </body>""")
    duration = 0.25
    _steps(m, d, duration)
    expected_displacement = 0.5 * G * duration**2
    expected_speed = G * duration
    displacement = 1.0 - float(d.qpos[2])
    speed = -float(d.qvel[2])
    return {
        "displacement_m": displacement,
        "speed_m_s": speed,
        "displacement_rel_error": abs(displacement - expected_displacement) / expected_displacement,
        "speed_rel_error": abs(speed - expected_speed) / expected_speed,
        "contacts": int(d.ncon),
    }


def sliding(dt):
    m, d = _model(dt, """<body pos="0 0 0.05">
        <joint type="slide" axis="1 0 0" damping="0"/>
        <joint type="slide" axis="0 0 1" damping="0"/>
        <geom name="block" type="box" size="0.05 0.04 0.05" mass="0.1"
              friction="0.3 0.005 0.0001"/>
    </body>""")
    _steps(m, d, 1.0)
    d.qvel[0] = 1.0
    mujoco.mj_forward(m, d)
    start_x = float(d.qpos[0])
    samples = []
    for step in range(round(0.6 / dt)):
        _steps(m, d, dt)
        t = (step + 1) * dt
        if 0.04 <= t <= 0.25:
            samples.append((t, float(d.qvel[0])))
    points = np.asarray(samples)
    slope, intercept = np.polyfit(points[:, 0], points[:, 1], deg=1)
    expected_deceleration = MU * G
    fitted_deceleration = -float(slope)
    expected_vel = 1.0 - expected_deceleration * points[:, 0]
    velocity_rms_error = float(np.sqrt(np.mean((points[:, 1] - expected_vel)**2)))
    return {
        "fit_deceleration_m_s2": fitted_deceleration,
        "fit_rel_error": abs(fitted_deceleration - expected_deceleration) / expected_deceleration,
        "fit_intercept_m_s": float(intercept),
        "velocity_rms_error_m_s": velocity_rms_error,
        "travel_m": float(d.qpos[0]) - start_x,
        "final_speed_m_s": float(d.qvel[0]),
        "sample_count": len(samples),
    }


def settling(dt):
    m, d = _model(dt, """<body pos="0 0 0.3">
        <freejoint/>
        <geom name="box" type="box" size="0.05 0.04 0.05" mass="0.1"
              friction="0.3 0.005 0.0001"/>
    </body>""")
    _steps(m, d, 4.5)
    samples = []
    for _ in range(round(0.5 / dt)):
        _steps(m, d, dt)
        total_force = 0.0
        max_penetration = 0.0
        for i in range(d.ncon):
            f = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, f)
            total_force += float(f[0])
            max_penetration = max(max_penetration, -float(d.contact[i].dist))
        samples.append((
            float(d.qpos[2]), float(np.linalg.norm(d.qvel[:3])),
            float(np.linalg.norm(d.qvel[3:])), max_penetration, total_force,
            int(d.ncon),
        ))
    a = np.asarray(samples)
    return {
        "mean_height_m": float(a[:, 0].mean()),
        "height_error_m": abs(float(a[:, 0].mean()) - 0.05),
        "max_linear_speed_m_s": float(a[:, 1].max()),
        "max_angular_speed_rad_s": float(a[:, 2].max()),
        "max_penetration_m": float(a[:, 3].max()),
        "mean_support_force_n": float(a[:, 4].mean()),
        "support_force_rel_error": abs(float(a[:, 4].mean()) - MASS * G) / (MASS * G),
        "min_contacts": int(a[:, 5].min()),
    }


def obstacle_fixture(dt=0.002):
    # P06 physical contact detection only; task/grasp failure logic belongs to 3C.
    obstacle = '<geom name="wall" type="box" pos="0.25 0 0" size="0.025 0.2 0.2" friction="0.3 0.005 0.0001"/>'
    m, d = _model(dt, """<body pos="0 0 0">
        <joint type="slide" axis="1 0 0" damping="0"/>
        <geom name="moving" type="sphere" size="0.05" mass="0.1"/>
    </body>""", obstacle, floor=False)
    moving = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "moving")
    wall = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "wall")
    d.qvel[0] = 1.0
    mujoco.mj_forward(m, d)
    seen = False
    max_x, max_speed = 0.0, 0.0
    for _ in range(round(0.5 / dt)):
        _steps(m, d, dt)
        max_x = max(max_x, float(d.qpos[0]))
        max_speed = max(max_speed, abs(float(d.qvel[0])))
        for i in range(d.ncon):
            if {int(d.contact[i].geom1), int(d.contact[i].geom2)} == {moving, wall}:
                seen = True
    return {"collision_detected": seen, "max_x_m": max_x, "max_speed_m_s": max_speed,
            "final_x_m": float(d.qpos[0])}


def support_removal(dt=0.002):
    # Explicitly withdraw a kinematic platform; the sphere remains a free body.
    support = """<body name="platform" mocap="true" pos="0 0 0.30">
      <geom name="support" type="box" size="0.15 0.15 0.02" friction="0.001 0.001 0.001"/>
    </body>"""
    m, d = _model(dt, """<body pos="0 0 0.37">
        <freejoint/>
        <geom name="sphere" type="sphere" size="0.05" mass="0.1"
              friction="0.001 0.001 0.001"/>
    </body>""", support)
    support_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "support")
    sphere_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "sphere")
    floor_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    _steps(m, d, 1.0)
    pre_height = float(d.qpos[2])
    initial_force = 0.0
    for i in range(d.ncon):
        if {int(d.contact[i].geom1), int(d.contact[i].geom2)} == {support_id, sphere_id}:
            f = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, f)
            initial_force += float(f[0])
    # 0.30 s withdrawal, then allow falling and settling on floor.
    n = round(0.30 / dt)
    for step in range(n):
        d.mocap_pos[0, 0] = 0.8 * (step + 1) / n
        _steps(m, d, dt)
    _steps(m, d, 2.0)
    floor_contact = any(
        {int(d.contact[i].geom1), int(d.contact[i].geom2)} == {floor_id, sphere_id}
        for i in range(d.ncon)
    )
    return {"pre_height_m": pre_height, "initial_support_force_n": initial_force,
            "floor_contact": floor_contact, "post_height_m": float(d.qpos[2]),
            "sphere_displacement_x_m": float(d.qpos[0]), "platform_final_x_m": float(d.mocap_pos[0, 0])}

@pytest.mark.parametrize("dt", DT)
def test_p02_freefall(dt):
    result = free_fall(dt)
    assert result["displacement_rel_error"] <= 0.02
    assert result["speed_rel_error"] <= 0.02
    assert result["contacts"] == 0


@pytest.mark.parametrize("dt", DT)
def test_p03_friction(dt):
    result = sliding(dt)
    assert result["fit_rel_error"] <= 0.05
    assert result["velocity_rms_error_m_s"] <= 0.03


@pytest.mark.parametrize("dt", DT)
def test_p04_stability(dt):
    result = settling(dt)
    assert result["height_error_m"] <= 0.002
    assert result["max_linear_speed_m_s"] <= 0.02
    assert result["max_angular_speed_rad_s"] <= 0.1
    assert result["max_penetration_m"] <= 0.002
    assert result["support_force_rel_error"] <= 0.05
    assert result["min_contacts"] > 0


def test_p05_timestep_convergence():
    falls = [free_fall(dt) for dt in DT]
    # Semiimplicit Euler's constant-gravity displacement global error is first order.
    errors = [x["displacement_rel_error"] for x in falls]
    assert errors[0] > errors[1] > errors[2]
    assert all(1.9 < a / b < 2.1 for a, b in zip(errors, errors[1:]))
    slides = [sliding(dt) for dt in DT]
    rests = [settling(dt) for dt in DT]
    # Report rather than require monotonicity for compliant contact; solution
    # differences must remain inside tolerance as dt is halved.
    assert max(x["fit_deceleration_m_s2"] for x in slides) - min(x["fit_deceleration_m_s2"] for x in slides) <= 0.05 * MU * G
    assert max(x["mean_height_m"] for x in rests) - min(x["mean_height_m"] for x in rests) <= 0.002


def test_p06_obstacle_contact():
    result = obstacle_fixture()
    assert result["collision_detected"]
    assert result["max_x_m"] < 0.19  # ideal wall contact center = 0.175 m
    assert result["max_speed_m_s"] <= 1.05


def test_p06_support_withdrawal():
    result = support_removal()
    assert abs(result["pre_height_m"] - 0.37) <= 0.002
    assert abs(result["initial_support_force_n"] - MASS * G) <= 0.05 * MASS * G
    assert result["floor_contact"]
    assert abs(result["post_height_m"] - 0.05) <= 0.002

def write_evidence(path):
    results = {"mujoco_version": mujoco.__version__, "integrator": "Euler", "solver": "Newton",
               "solver_tolerance": 1e-12, "solver_iterations": 100, "mass_kg": MASS, "gravity_m_s2": G,
               "kinetic_friction": MU, "free_fall_reference": {"displacement_m": G * 0.25**2 / 2, "speed_m_s": G * 0.25},
               "sliding_reference": {"deceleration_m_s2": MU * G, "stop_travel_m": 1 / (2 * MU * G)},
               "support_force_reference_n": MASS * G,
               "dt_results": {str(dt): {"P02": free_fall(dt), "P03": sliding(dt), "P04": settling(dt)} for dt in DT},
               "P06_obstacle": obstacle_fixture(), "P06_support_removal": support_removal()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    write_evidence(Path("validation/results/physics_validation.json"))

