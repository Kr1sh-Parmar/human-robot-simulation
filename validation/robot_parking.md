# Shared-workcell robot parking verification

## Scope and design

The failed sequential seed42 episode showed that exclusive scheduling alone does not prevent geometric conflicts. The robot's retreat endpoint after A2 was too close to the human A1 carrying route. The new trusted `robot.parking.RobotParkingController` returns the released, opened Panda to the fixed `panda_home` workcell configuration, using the collision-aware joint planner and native position servo on the same authoritative 2 ms clock. Neither planning nor execution assigns live arm qpos. The planner copies the measured scene to scratch data and checks contact and signed human/obstacle separation at each 0.015 rad joint-space sample. Plan samples require at least 0.12 m separation; the runtime protective separation remains 0.10 m, unchanged. Live position tracking, joint limits, unexpected contacts, supervisor events, and endpoint error/rest are checked. The 0.20 m slowdown recommendation is propagated through the new motion-controller time-scaling API when the shared scheduler invokes it. No independent hardware braking validity claim.

The explicit parking proof checks all seven joint angles within 0.005 rad of the declared target, speed <=0.03 rad/s, commanded and measured open fingers, unexpected contacts and at least 0.12 m measured separation from human and obstacle geometries. It requires a collaborative scene with human geometry, not a generic arm scene. The scheduler must still require absence of held parts and prohibit concurrent human motion while parking; open fingers are not an object-release verification. The target is the nominal home qpos from the existing XML (rad): `(0., 0., 0., -1.57079, 0., 1.57079, -.7853)`. It is fixed for this workcell; not asserted safe for arbitrary workcells or human routes.

## Measurements

Seed42, native human workcell, 300 initial settle ticks, A2 grasp→release, robot parking, human A1 and A3. An independent probe completed the following:

| Stage | Terminal tick | Elapsed ticks | Result |
|---|---:|---:|---|
| Robot A2 | 9528 | 9228 | Completed, 79.106 mm lift, 0.516 mm placement error, 0.000572 rad angle error |
| Park | 11024 | 1496 | Direct checked trajectory; endpoint error 0.00001794 rad; measured parked proof true |
| Human A1 | 22109 | 11085 | Completed, physical placement predicate passed |
| Human A3 | 30994 | 8885 | Completed, physical placement predicate passed |

Clearance reporting samples every 10 ticks (20 ms) and uses a capped value at 0.25 m: all samples were at least 0.25 m apart in this experiment. Parking additionally uses an independent live safety supervisor every prepared and completed physics tick and checked separation of the planned trajectory in scratch. During human A1 and A3, maximum measured robot joint drift remained below 0.000018 rad. Forcing the actual retreat endpoint back to home without native execution was not used. In a separate human-only route probe the nominal home geometry also maintained capped 0.25 m sampled separation across A1 then A3. After 300 initial settling ticks under original home controls, gravity causes approximately 0.00657 rad max joint offset; park verification therefore deliberately fails until actual corrective parking is executed.

Unit tests in `tests/test_robot_parking.py` verify measured pose/velocity/gripper/proximity rejection, native actuator motion and shared-clock behavior, factor-limited speed command, cancellation and rejection of unowned clock steps. Reproducible protocol:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_robot_parking.py
.\.venv\Scripts\python.exe validation/verify_robot_parking.py --out validation/results/robot_parking_seed42.json
```

## Limits

The test validates only the released A2 robot route and human A1/A3 routes in the nominal geometry. Sample checks are not continuous swept-volume proofs or industrial safety certification; the earlier failed traces are retained. Speed scaling is reference scaling, not an actual hard instantaneous braking limit. A full assembly task graph and shared-zone admission/recovery remain separate gates. Static parking is conservative, not evidence of safe simultaneous motion. Other configurations, changed payloads and human routes require independent verification.
