# A8 native simulated inspection verification (2026-12-20)

## Scope and interpretation

`src/hrc_studio/human/inspection.py` implements a shared-clock human inspection recipe, not an image-recognition or human-eyesight model. The surrogate moves its empty hand through two distinct non-contact front stations and a final safe return. Its trusted synthetic sensor checks actual native rigid-body position/orientation relative to the reference frame, velocity, positive contact-support loads, penetration and custody/agent-contact predicates for every part in `FULL_ASSEMBLY`. It stores the two station observations and a final park recheck. Consecutive sampling spans 250 ms at each station; a missing part, bad pose, missing support or unexpected contact causes failure rather than acceptance. The separate task coordinator must record an inspection acknowledgement and execution acknowledgement, then independently satisfy its 500 ms physical completion dwell; the inspection controller cannot assign itself task success.

## Dedicated acceptance tests

`tests/test_human_inspection.py` initializes a physically pre-seated **v2 native fixture** using the graph's target transforms, settles it for 500 native ticks, and uses the actual Panda parking controller before inspection. This initial fixture setup is explicitly **not** credited as A1–A7 physical execution. During A8, the authoritative backend receives exactly one step per successful controller preparation and per-tick safety checks. No joint/free-body pose is assigned by the inspection recipe. Only initial fixture generation uses explicit free-joint placement.

Command run from project root (PowerShell):

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONIOENCODING='utf-8'
.\.venv\Scripts\python.exe -m pytest -q -s tests/test_human_inspection.py
```

Observed: **4 passed in 21.66 s** on 2026-12-20; no controller edits needed for this test.

| Check | Native result |
|---|---|
| A8 start after verified robot parking | Tick 572 |
| Front-left inspection | Tick 4687, consecutive 250 ms dwell |
| Front-right inspection | Tick 5952, consecutive 250 ms dwell |
| Parked final recheck | Tick 7132 |
| Inspection recipe duration | 6560 ticks = 13.120 s |
| Independent task-completion dwell | 250 ticks = 0.500 s; A8 success at tick 7382 |
| Minimum observed human/robot separation | At least 0.25 m, the monitor's reporting cap |
| Required support evidence | All eight components, positive normal loads on all declared support bodies |
| Task credit and custody | Empty hand throughout; no retained reservations after verified task completion |
| Misassembled fixture (tab_2 left on its source pad) | Immediate actual position/support failure. No physics step or inspection credit. |
| Shared-clock contract | Reject finish-without-prepare and duplicate prepare; reject two actual steps instead of one and unauthorized step. |
| Cancellation | No inspection credit, no further native ticks requested. |

This establishes the A8 native station recipe and isolated scheduler certification in a physically valid initial final-assembly fixture. The integrated A1–A8 episode must still be demonstrated separately. The monitor reports the capped geometric human/robot distance, not a certified safety distance; the idealized inspection measures hidden fixture truth rather than reconstructing it from cameras. Future vision/perception research must replace this trusted synthetic inspection sensor and validate independent observability, without exposing these private measurements directly to decision policies.
