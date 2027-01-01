# Guarded v1 workcell – physical obstacle intrusion

Date: 2026-12-20. This optional synthetic environment disturbance is separate from all baseline scenes and the reachable-tab v2 layout.

## Implementation and scheduler contract

- `assets/workcells/assembly_human_intrusion_v1.xml` includes the original human v1 scene and adds a native collision sphere `intrusion_probe` with radius 50 mm. Its authored home pose is `[.32,-1.10,1.17]` m in the outside aisle. The path ends at `[.32,-.85,1.17]` m, approaching the existing human torso but never intentionally contacting any agent or part.
- `src/hrc_studio/task/intrusion.py`: `ObstacleIntrusion(backend,start_tick=450,approach_ticks=500,hold_ticks=50,retreat_ticks=500)` validates the versioned geom/mocap identity, initial pose, integer timing and a 0.25 m/s command displacement limit. The 2 ms physics clock is unchanged. Call `prepare_tick()` once before the first refreshed native safety reading each tick (also during protective stop), then advance the backend once via the authoritative scheduler. Subsequent skipped/repeated ticks or changed external poses are rejected. `status` and `events` are immutable dataclasses suitable for `asdict`. An unexpectedly obstructed endpoint retains the last pose and emits `blocked` (the scenario must report failure or externally stop, never silently claim a completed disturbance).
- Each nonstationary update is at most 0.5 mm and checked in native MuJoCo against physical collision geometry with a 10 mm endpoint gap. No part pose, robot joint state, safety threshold, task state, or authoritative clock is manually advanced by the intrusion controller. The safety supervisor itself observes the obstacle via its existing `intrusion` prefix and measures actual positive native signed separation.

## Component verification (native, stationary agents)

`OPENBLAS_NUM_THREADS=1` with the project `.venv/Scripts/python.exe -m pytest -q tests/test_intrusion.py`: **3 passed in 3.09 s**. Covers actual scene bounded script, no intrusion contacts, slowdown/stop/resume by native proximity, speed/tick contract rejection, and an independently obstructed path held without a teleport.

`validation/verify_obstacle_intrusion.py validation/results/obstacle_intrusion_component_20261220.json` captured the 1530-tick run with MuJoCo 3.3.7 and fixed 2 ms timestep, wall time 3.424 s, model asset SHA-256 `d469c9fe4f8f5d53b636d16e9c65126c3047f703cee0ae0fc594e1a3898d2cc7`:

| Measurement | Result |
|---|---:|
| Peak commanded obstacle speed | 0.250 m/s |
| Closest measured obstacle gap | 90.0 mm |
| Slowdown | tick 730, 199.5 mm |
| Protective stop | tick 930, 99.5 mm, `obstacle_proximity` |
| Hysteretic resume | tick 1083, 131.5 mm |
| Speed restored | tick 1219 |
| Intrusion/contact samples | 0 |
| Script complete, initial pose restored | tick 1500 |
| Motion permitted after script | yes |

This is sampled endpoint obstacle motion in a synthetic fixed-stance human surrogate, not a swept-volume/continuous collision guarantee, biological injury assessment, certified industrial safety, or native task interruption/recovery evidence. The component test uses stationary agents; integrated active-task interruption, replay, retry, release/custody outcomes must be reported separately from this result.
