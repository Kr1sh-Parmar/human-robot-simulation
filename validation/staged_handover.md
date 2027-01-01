# Native support-mediated staged handover (2026-12-20)

Scope: **human donor -> fixed transfer support -> robot recipient**, one left block, with independent release/rest proof. This is not simultaneous direct human-to-gripper handover. It reuses the kinematic human's existing idealized native weld and the Panda's contact/friction grasp; no part pose assignment occurs during the integrated run. No default preset or existing workcell asset changes.

## Implementation and safety

- `assets/workcells/assembly_handover_v1.xml`: includes the v1 human assembly unchanged, adds static fixture `transfer_pad` at (-.08, -.34, .905) m with half-extents (.035, .027, .005) m and a block-center target `.025` m above the body origin. It occupies a previously empty region in the common reach envelope. Prior handover pad and parts remain unchanged.
- `src/hrc_studio/task/handover.py`: `StagedHandover` caller-driven `prepare_tick` and `finish_tick` enforce the same 2 ms physics clock; no internal advancing of physics. Requires verified A1 and parked agents before donor begins. Tracks human grasp and release; samples actual target pose, positive physical support, linear/angular rest, penetration, no held/agent contact, and both park proofs at successive ticks for at least 500 ms before robot recipient can be constructed. Loss of a proof fails closed. Recipient uses existing A3 native profile except source support. Safety monitor checks before and after each authoritative step, plus refreshed commanded geometry preflight, and applies the independent speed reference. A stopped condition terminates with retained custody; does not silently retry.
- Robot custody is conservatively reserved on initial finger contact before the separate bilateral contact criterion verifies the actual grasp. Source reservation belongs to the trusted caller. The controller's `reserved` flag expresses that release is not authorized by the recipe itself; it is not a standalone task-lock manager. The separate positive test applies the TaskCoordinator lock across both internal stages under an accountable final robot executor and samples the independent final dwell. General scheduler admission/dual executor accounting remains pending.
- A completed recipe does not itself prove full assembly or grant A3 graph credit. Cancellation preserves actual child grasp. The same fixed .10 m stop/.20 m slow thresholds are retained. No human biomechanical or industrial safety certification is claimed.

## Reproduce the actual integrated run

From `C:\HRC\hrc-lab-studio` (PowerShell):

    $env:PYTHONPATH='src'
    $env:OPENBLAS_NUM_THREADS='1'
    .\.venv\Scripts\python.exe -u validation/verify_staged_handover.py --output validation/results/staged_handover_replay_new.json

Result: `validation/results/staged_handover_probe_20261220.json`. Seed42 robot park and actual A1 from the reset scene, not a pre-seated base. Native park passed tick372; A1 completed tick11457 with positive physical base predicate. The donor and recipient moved the same dynamic free-joint part. No direct pose rewrite during the episode. A3 recipient passed the actual bilateral force, lift, release, target and 500 ms settled support criteria. Probe runtime 81.19 s for handover segment (excluding park and A1), recorded with concurrent development processes; not a pure benchmark.

| Native event | Tick | Relative handover time (s) |
|---|---:|---:|
| Donor start | 11457 | 0 |
| Human weld custody | 14817 | 6.720 |
| Human release, not yet verified | 18162 | 13.410 |
| Donor parked and positive supported rest; dwell starts | 20412 | 17.910 |
| 250 consecutive 2 ms intervals proved; recipient admitted | 20662 | 18.410 |
| First conservative robot contact custody | 23874 | 24.834 |
| Robot releases | 29140 | 35.366 |
| Physical final placement and supported-rest proof | 30140 | 37.366 |

Minimum measured human-robot separation 0.14549630158255725 m. One slowdown at tick21698 (0.19969073885 m, 0.5 speed reference), restored tick27200 (0.20007915971 m, 1.0 reference), zero protective stops. Actual max measured lift 0.08887981653747301 m; final error 0.15489738775545148 mm, angle 0.00311569 deg, 250 stable ticks. BASE and LEFT physical predicates both positive at endpoint, recipient no longer holds the component. Standalone probe leaves reservation authorization with caller; independent ledger dwell in separate pytest acceptance.

Post-run SHA256 (file contents unchanged by this stream during run):
- handover.py: 444572949be24b9af0cf8e91e79a8c647b2a86c02b1b484847bf044560093188
- assembly_handover_v1.xml: dcf7db6e5ba9d4fc2c122a0d97474449b59b0a4955f32b708588cca051a3555f
- verify_staged_handover.py (probe-run version): 4afec900381836c12a07793f4005dbb9e38b5e64f1d955a0e9f554ae734f7035

After the probe, runner-only provenance and exclusive output creation were added (current SHA256 d2563d0008c623ac01ab8f401125f65c12e8d440024da462651c30ff00f101f8); replay now requires a fresh `--output` filename and records source/workcell hashes and runtime versions. Tested existing-output refusal; no full rerun of this runner-only patch yet. Original measured JSON retained unchanged.

Native component tests: `python -m pytest -q tests/test_staged_handover.py -k 'not native_staged_transfer'` -> 3 passed in 28.65 s (missing A1 rejection, unexpected external clock, cancel with actual weld custody retained). Positive fixture-based ledger test: `python -m pytest -q tests/test_staged_handover.py -k native_staged_transfer` -> 1 passed in 106.19 s. In this separate test the base is placed at its target in the initial fixture and settled before motion (not credited with A1 execution). Native human donor and contact-based Panda recipient moved the left block, the real A3 ledger held explicit part/pad/exclusive handover reservations throughout, both physical custody phases were observed, support dwell was sampled, and a separate final 250-tick coordinator dwell succeeded and released all ledger reservations. Thus four dedicated tests passed over these two invocations. Runtime Python 3.12.5, MuJoCo 3.3.7, NumPy 2.5.5.

## Limitations and integration next

Explicit support-mediated transfer only. A1 is still human-only here; A3 final recipient is Panda, but donor motion must be treated as an internally reserved human operation. A full matched scenario would need an additional separate versioned asset/preset, exclusive reservation for both executors, pad and A3 resources, task attempt IDs, UI/event adapter, proper recovery and retry policies, and robust sampling of base poses and seeds. The native probe is a single nominal seed and does not establish arbitrary fixture relocation feasibility, safe simultaneous motion, direct human-to-robot shared grip, or real world safety. Preserve ordinary guarded v1/v2 presets.


