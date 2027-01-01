# Shared workcell geometric protective supervision — checkpoint 5C

## Scope and interface

`hrc_studio.task.safety.SafetySupervisor` monitors collision-enabled
robot and human geometry as well as explicitly named obstacle/intrusion
geometry in the same MuJoCo model and data as the experiment. Geometry
does not depend on a policy's proposed utility or its internal beliefs.
The monitor uses MuJoCo's signed geom distances, endpoint contacts and a
bounding-sphere rejection pass. A category absent in the scene is
reported as None, and distance measurements beyond the configured cap
are reported as lower bounds (the cap, with no closest pair).

- Defaults: stop at or below 0.10 m; slowdown below 0.20 m;
  release no earlier than 0.12 m, with 25 consecutive sampled clear
  physics ticks. These are experiment settings, not safety-certified limits.
- `observe()` samples the endpoint; `observe(refresh_kinematics=True)`
  recomputes geometry transforms for command preflight without stepping.
- The reading provides signed closest distance, closest geometry/body
  pair, stop status, reason, dwell count and speed limit factor (0, 0.5, 1).
- `evaluate(snapshot, candidates)` rejects feasible dispatch/assign
  alternatives while stopped; other existing rejections remain intact.
- External stop requests remain latched until removed; the same geometric
  release conditions then apply. Trace events describe stop, reason change,
  release and speed-factor changes.
- Repeated observations in one tick cannot satisfy consecutive-clear
  dwell, nor can skipped ticks. Backend resets require monitor reset.

## Evidence

Run from repository root:

```powershell
.venv/Scripts/python.exe -m pytest -q tests/test_safety_supervisor.py
```

Result on 19 December 2026: **11 passed**. Native MuJoCo spheres yield
0.02 m separation and -0.02 m penetration for the specified test
positions. Actual shared scene test verifies the Panda and human collision
geometry are monitored, including an intentionally injected pre-step
human-hand penetration. An independently loaded obstacle workcell checks
obstacle classification, and the tests also check thresholds, speed
events, release timing, external stop and action masking.

## Integration and limits

The monitor does not advance time, drive actuators or itself brake/hold
a moving robot. The trusted scheduler must gate proposed actions, preflight
mocap moves and restore unsafe proposed transforms, coordinate stop/hold
and recovery, and apply any nonzero reduced speed factor. A monitor report
alone cannot establish safe stopping distance or absence of contact.
Sampling is discrete rather than continuous swept-volume analysis;
proximity is geometrical rather than a validated model of impact force,
human injury, reaction time or actual hardware stopping dynamics.
Only collision geoms with the declared names are monitored; verify geometry
counts and categories whenever a scene changes. No claim of hardware
compliance, person safety, or H03 end-to-end completion follows from these
component tests.
