# Phase 0B — Runtime feasibility and technology decision

Status: **verified**, 2026-12-18.

## Environment and installation

Python 3.12.5 AMD64 on Windows build 26300. The initial host probe returned 16 logical / 10 physical CPU cores, 25.46 GB memory, and roughly 35 GB disk space available. CIM GPU enumeration was unavailable, but the successful OpenGL context directly reports NVIDIA GeForce RTX 3050 6GB Laptop GPU and OpenGL 4.6.0 NVIDIA 581.86.

The original global Python environment lacked MuJoCo, Qt, pytest and scientific learning packages. The package proxy did return Windows wheels. A separate local virtual environment was created and installed without mutating the global interpreter:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: --retries 1 --timeout 25 mujoco==3.3.7 PySide6-Essentials==6.8.3 setuptools==80.9.0 wheel==0.45.1 pytest==8.3.5
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe tools\probe_runtime.py --out validation\runtime_probe.json
```

Installation and pip check succeeded. Exact runtime dependency versions from the probe are recorded in runtime_probe.json; final lock and packaging belong to Phase 1. SciPy, scikit-learn, torch, Gymnasium and Stable-Baselines3 are still uninstalled. Install these as the relevant phases need them, after checking compatibility and updating the environment lock. No GPU-only learning dependency is required in this phase.

## Executed evidence

The probe executes separate subprocesses with a 45-second timeout, leaving each native context isolated. Its XML scene contains a 0.2 kg sphere of radius 0.05 m, starting at 1 m above a ground plane. Physics uses 2 ms RK4.

| Test | Result | Acceptance |
|---|---|---|
| MuJoCo import | 3.3.7 loaded | Pass |
| Gravity at 0.2 s | analytical 0.8037999999999996 m, numerical 0.8038000000000004 m, abs error 7.77e-16 m | Pass (<1e-5 m) |
| Settled sphere | center 0.049632818 m, 1 contact, finite position | Pass (within 5 mm ideal center) |
| 5,000 minimal physics steps | 0.04423 s, 113,042 steps/s, 226 simulated seconds/wall second | Pass as evidence of functioning runtime |
| Native camera render | 320 × 240 RGB; pixels 0–172; 40 frames in 0.01606 s | Pass (nonconstant RGB image) |
| GPU renderer | RTX 3050 6GB Laptop GPU; OpenGL 4.6.0 | Pass |
| Qt desktop | PySide6/Qt 6.8.3, windows platform, shown widget and captured 400 × 200 pixels (DPI adjusted) | Pass |
| Dependency check | No broken requirements found | Pass |

Raw results: [runtime_probe.json](runtime_probe.json). Re-executable [probe script](../tools/probe_runtime.py). The script was run twice; all three subprocesses passed each time, including the second run with the OpenGL vendor/renderer query.

## Decision

Use MuJoCo 3.3.7, PySide6 Essentials 6.8.3, NumPy 2.5.5, and Python 3.12.5 for initial development on Windows. The tested native OpenGL pipeline produces frames without relying on a cloud service or a separate physics implementation. Keep 2 ms simulation step as the initial engineering target, with separate 10 ms robot control and 20 ms human motion rates subject to Phase 2–4 convergence and controller tests. The minimal scene tests prove the availability of physics and rendering. They do not establish complete workcell performance or industrial/behavioural simulation fidelity.

The Qt proof verifies a desktop widget independently of MuJoCo rendering. Integration of rendered frames in the Qt window, graphics thread ownership, camera interaction, performance in the production scene, clean workstation packaging, and long-running safety/recovery behaviour still require their planned phase tests. No claim is made that nominal 2,490 FPS in a tiny offscreen 320 × 240 scene holds for a full articulated workcell. Numerical tolerances and resource use must be remeasured with final scene/robot assets.
