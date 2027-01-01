"""Run isolated runtime smoke probes and save a machine-readable report.

Execute with the project environment:
    python tools/probe_runtime.py --out validation/runtime_probe.json
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

XML = """
<mujoco model="runtime_probe">
    <option timestep="0.002" gravity="0 0 -9.81" integrator="RK4"/>
    <visual><global offwidth="320" offheight="240"/></visual>
    <worldbody>
        <light pos="0 -1 3"/>
        <camera name="probe" pos="1.5 -3 1.4" xyaxes="0.8944 0.4472 0 -0.1309 0.2618 0.9562"/>
        <geom type="plane" size="2 2 0.1" rgba="0.4 0.5 0.6 1" friction="0.8 0.01 0.001"/>
        <body pos="0 0 1">
            <freejoint/>
            <geom type="sphere" size="0.05" mass="0.2" rgba="0.2 0.9 0.5 1"/>
        </body>
    </worldbody>
</mujoco>
"""


def hardware():
    result = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "architecture": platform.machine(),
        "logical_cores": os.cpu_count(),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "disk_bytes": dict(zip(("total", "used", "free"), shutil.disk_usage(Path.cwd()))),
    }
    try:
        import psutil
        result["memory_bytes"] = psutil.virtual_memory().total
        result["physical_cores"] = psutil.cpu_count(logical=False)
    except ImportError:
        # Memory fallback for Windows hosts with no optional psutil.
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class Memory(ctypes.Structure):
                _fields_ = [
                    ("length", wintypes.DWORD), ("load", wintypes.DWORD),
                    *[(name, ctypes.c_ulonglong) for name in ("total_phys", "avail_phys", "total_page", "avail_page", "total_virtual", "avail_virtual", "avail_extended")],
                ]

            data = Memory()
            data.length = ctypes.sizeof(data)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(data)):
                result["memory_bytes"] = data.total_phys
    return result


def physics():
    import mujoco
    import numpy as np
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    steps = 100
    for _ in range(steps):
        mujoco.mj_step(model, data)
    expected_z = 1 - 0.5 * 9.81 * data.time ** 2
    z = float(data.qpos[2])
    error = abs(z - expected_z)
    assert error < 1e-5, (z, expected_z)
    for _ in range(600):
        mujoco.mj_step(model, data)
    rest_z = float(data.qpos[2])
    assert np.isfinite(data.qpos).all()
    assert abs(rest_z - 0.05) < 0.005, rest_z
    assert data.ncon > 0
    n = 5000
    start = time.perf_counter()
    for _ in range(n):
        mujoco.mj_step(model, data)
    sec = time.perf_counter() - start
    return {
        "mujoco_version": mujoco.__version__,
        "timestep_s": model.opt.timestep,
        "free_fall_time_s": steps * model.opt.timestep,
        "analytic_z_m": expected_z,
        "measured_z_m": z,
        "absolute_error_m": error,
        "rest_z_m": rest_z,
        "contact_count": data.ncon,
        "steps_measured": n,
        "wall_time_s": sec,
        "steps_per_wall_second": n / sec,
        "simulated_seconds_per_wall_second": n * model.opt.timestep / sec,
    }


def render():
    import mujoco
    import numpy as np
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, height=240, width=320) as renderer:
        renderer.update_scene(data, camera="probe")
        frame = renderer.render()
        assert frame.shape == (240, 320, 3)
        assert np.ptp(frame) > 0
        graphics = {}
        try:
            from OpenGL import GL
            for name, attr in (("vendor", GL.GL_VENDOR), ("renderer", GL.GL_RENDERER), ("opengl_version", GL.GL_VERSION)):
                value = GL.glGetString(attr)
                graphics[name] = value.decode(errors="replace") if value is not None else None
        except Exception as exc:
            graphics["query_error"] = str(exc)
        start = time.perf_counter()
        for _ in range(40):
            mujoco.mj_step(model, data)
            renderer.update_scene(data, camera="probe")
            renderer.render()
        sec = time.perf_counter() - start
        return {
            "shape": list(frame.shape),
            "minimum_pixel": int(frame.min()),
            "maximum_pixel": int(frame.max()),
            "graphics": graphics,
            "frames_measured": 40,
            "wall_time_s": sec,
            "frames_per_second": 40 / sec,
            "note": "Small 320x240 native render; not a complete workcell benchmark.",
        }


def qt():
    from PySide6 import __version__
    from PySide6.QtCore import Qt, QTimer, qVersion
    from PySide6.QtWidgets import QApplication, QWidget, QLabel, QVBoxLayout
    app = QApplication([])
    window = QWidget()
    window.setWindowTitle("HRC Lab runtime probe")
    window.resize(320, 160)
    label = QLabel("HRC Lab Studio – runtime probe")
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    QVBoxLayout(window).addWidget(label)
    window.show()
    app.processEvents()
    pixels = window.grab()
    assert not pixels.isNull()
    result = {
        "pyside_version": __version__,
        "qt_version": qVersion(),
        "platform_plugin": app.platformName(),
        "widget_visible": window.isVisible(),
        "width_px": pixels.width(),
        "height_px": pixels.height(),
    }
    QTimer.singleShot(100, app.quit)
    app.exec()
    window.close()
    return result


PROBES = {"physics": physics, "native_render": render, "qt_window": qt}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="validation/runtime_probe.json")
    p.add_argument("--single", choices=PROBES)
    args = p.parse_args()
    if args.single:
        print(json.dumps(PROBES[args.single](), allow_nan=False))
        return

    report = {"host": hardware(), "packages": {}, "probes": {}}
    for name in ("mujoco", "PySide6-Essentials", "numpy", "scipy", "scikit-learn", "pytest", "torch", "gymnasium", "stable-baselines3", "setuptools", "wheel"):
        try:
            report["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["packages"][name] = None
    for name in PROBES:
        try:
            proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--single", name], capture_output=True, text=True, timeout=45)
            result = {"returncode": proc.returncode, "passed": proc.returncode == 0}
            if proc.returncode == 0:
                result["measurements"] = json.loads(proc.stdout.strip().splitlines()[-1])
            else:
                result["stderr"] = proc.stderr[-4000:]
            if proc.stderr and proc.returncode == 0:
                result["warnings"] = proc.stderr[-4000:]
        except subprocess.TimeoutExpired:
            result = {"passed": False, "error": "45 s timeout"}
        except (IndexError, json.JSONDecodeError) as exc:
            result = {"passed": False, "error": str(exc)}
        report["probes"][name] = result
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    if not all(item["passed"] for item in report["probes"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

