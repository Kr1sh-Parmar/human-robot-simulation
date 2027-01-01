# Native tail-overlap validation (20 Dec 2026)

## Research scope

One narrowly bounded concurrency pattern in `assembly_human_v2.xml`: while the human has released the base, is moving toward its final idle position, and has not relinquished its A1 reservation, the robot starts independent A2 cover staging. This tests whether a conservative workspace policy can recover some productive overlap without weakening protective stop thresholds. Both tasks complete through native physical movement; neither starts pre-seated. This is **not** safe concurrent carrying, unrestricted parallelism, real-world safety certification, or whole-assembly concurrent verification.

`task/overlap.py` requires the exact human A1 controller and `park` stage, model/layout identity, free robot and actual robot park proof, absence of held parts/welds, measured base pose/support/rest and 200 mm or greater initial human–robot clearance. It checks the whole articulated left-arm collision envelope (capsule/sphere projection entirely on the front side of Y=-0.44 m), verifies transforms against current mocap state, and requires wrist position on the declared park segment from (0.08,-0.44,1.15) to (0.08,-0.59,1.08) within 5 mm. These checks are not based merely on separate resource locks or a stage label.

The shared-clock benchmark starts with actual robot parking, dispatches A1 via the ledger, then admits A2 only when the above gate succeeds. Existing safeguards remain independent: 100 mm stop, 120 mm hysteretic resume, 200 mm slow threshold; applied command speed scaling, native endpoint monitor before and after every step, hard cancellation and reservation retention on failure, independent 500 ms coordinator postcondition dwell. Both tasks exclusively own their distinct resources until verified. The terminal run checks both placements again. `a1_tail_continuation()` enforces original controller identity, `park`/`settle` stage, no custody and whole-arm envelope on every pre-step during the active tail. Successful A1 completion removes its ledger reservation but DOES NOT allow a new human task before A2 ends. If this feature is integrated in the scheduler, only unmask A2:robot at admission, leave all other capabilities/rejections unchanged, and enforce continuation before stepping (rollback mocap and cancel safely when violated). No latent state or private geometry enters decision policies.

## Initial evidence

`results/safe_overlap_tail_seed42_20261220.json`: original gate revision, MuJoCo 3.3.7, NumPy 2.5.5, 2 ms clock. Admission at tick 10768 with wrist (0.08000,-0.4748214,1.13375) and >=250 mm reported clearance. Terminal tick 20275 (40.55s total simulated from reset, including initial settling and parking); both A1 and A2 succeeded, 6 tasks intentionally pending, both final physically checked, no reservations or protective events. Shared prepare overlap 689 ticks = 1.378s; measured wrist and robot arm displacement each >1e-7 units simultaneously for 43 ticks. Overall and overlap minimum separation reported at measurement cap 250 mm: means **at least 250 mm**, not precise uncapped separation. Wall runtime 112.61 s. This is more conservative than original unsafe simultaneous A1/A2 startup; both old and guarded defaults remain unchanged.

The current gate revision additionally checks native model name and command-stage continuation; the strengthened validator records full package source map before/after and larger simultaneous displacement criteria (joint L2 delta >0.00002 rad and wrist delta >0.0001 m per step), avoiding insignificant servo drift credit. Its separate native repeat succeeded: `results/safe_overlap_tail_seed42_strict_20261220.json`, identical admission/terminal times and same 689 overlap ticks; 40 of the 43 actual dual-movement samples also exceeded the substantial displacement thresholds. Maximum shared-step joint delta 0.0027948425 rad, wrist delta 0.0029558831 m; zero safety events, no reservations. A1 verified at tick 11708 and A2 at tick 20275; wall runtime 59.297 s. Complete Python source fingerprint changed only the concurrently edited `collaboration.py`, not imported by this isolated validator, and no other hashed source changed. Initial parking check initially failed because home keyframe had not yet passed actual open/rest/park proof; fixed benchmark to execute `RobotParkingController` before A1, not assign the pose.

## Reproduce

Run in PowerShell from `C:\HRC\hrc-lab-studio` (native environment already installed):

```
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe validation/verify_safe_overlap.py --seed 42 --output validation/results/safe_overlap_replay_unique.json
.\.venv\Scripts\python.exe -m pytest tests/test_safe_overlap.py -q
```

Output file must not exist. Five native denial/envelope/continuation tests passed in 1.83 s. The benchmark is headless native physics; it is not a desktop launch preset. Unit/component negative fixtures deliberately change only scratch/fixture poses to challenge the envelope; no such direct positions occur in the benchmark. A full-assembly or desktop opt-in profile needs an independent integrated scheduler run with identical safety settings before claiming success.

