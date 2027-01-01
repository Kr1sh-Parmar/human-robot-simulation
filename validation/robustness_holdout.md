# Phase 8C - predeclared native scenario robustness holdout

Design: `configs/robustness_holdout_20261221.json`. Runner:
`validation/run_robustness_holdout.py`. Native MuJoCo session, unchanged
guarded sequential three-task workcell and 2 ms physics. The matrix is a small
scenario acceptance gate, not a statistical estimate of robustness.

## Declared protocol

The full matrix and model parameters were serialized before any episode was
started. Python 3.12, MuJoCo 3.3.7. Freeze snapshot
`C:\HRC\tmp\studio_robustness_holdout_20261221`; runner records SHA256 of
itself and every source, asset and data file, requires the same hashes before
and after each episode and at commit. The exact canonical design and trial
config fingerprints are retained in the manifest. Native trial files are
atomic SHA256 envelopes; no missing or technical failure receives credit.
Trajectory samples every 500 ticks and the terminal tick preserve qpos, qvel,
human/robot mocap data, body poses, task statuses, etc.; these are recorded
poses, not checkpoints for continuing simulation.

| Condition | Held-out seed | Horizon | Disturbances |
|---|---:|---:|---|
| Recoverable | 845019 | 90,000 ticks / 180 s | Human unavailable 0–13,750; forced actual A2 first-close actuator fault, then retry; outcome observation delay 137 ticks, 0.4 dropout, log-duration noise SD 0.22 |
| Missing / deadline | 845021 | 1,937 ticks / 3.874 s | Authored missing cover, human unavailable for entire horizon, observation delay 83 ticks, 0.5 dropout, log-duration noise SD 0.18 |

Each condition is executed with both `synthetic_worker` and
`empirical_timing_worker`, holding all other configuration (except display
label) constant within each condition. Both use worker pacing, initial fatigue
0.42 and skill 0.62. The empirical model uses a fit to relative timing data
from CW1, CW2 and CW3 only (CW4 excluded), preserving source file hashes and
fit parameters; fatigue, skill, absolute task timing and the scenario fault
probabilities are not empirically calibrated. No study result changes the fit.

Acceptance criteria were encoded before launch: truthful bounded terminal
reason, no retained task/executor reservations, no false full assembly,
actual human availability event, no safety stop on these scoped trajectories;
for the recoverable condition, actual actuator-fault evidence, failed-attempt
evidence, attendance return, three physically verified tasks and actual paced
human attempts. For the blocked condition, deadline exactly at the horizon,
no dispatch, no completed task and no scope completion. The observation
channel is configured for delay/dropout/noise; raw per-packet sensor corruption
events are not retained by the native report and are not independently
measured by this gate. The blocked case cannot exercise actual pacing or
outcome sensing because no task is feasible. No results imply industrial
safety or general-purpose policy superiority.

Run a fresh output from an unchanged matching runtime / source snapshot:

    $env:PYTHONPATH = (Resolve-Path .\src)
    .\.venv\Scripts\python.exe validation/run_robustness_holdout.py configs/robustness_holdout_20261221.json validation/results/robustness_new --workers 4

Use the original frozen source path to reproduce the exact manifest when the
main repository has changed. A fresh output directory is mandatory when source
or runtime differs. A retained technical failure is not erased or re-run by
resume. Native episodes are distinct from the small design-validation unit
tests in `tests/test_robustness_holdout.py` (5 passed, 0.60 s). The previously
invalid fatigue scenario preset's model ID was corrected to `synthetic_worker`.

## Results

Results will be accepted only when every declared native episode has an intact
manifest-linked envelope and passes its predeclared checks.

Actual records: `validation/results/robustness_holdout_20261221/`
(manifest, four hashed complete native trial envelopes and summary).
All four predeclared checks sets passed; no technical failures.

| Condition / model | Seed | Tick | Physical tasks | Failed attempts | Native seconds | Wall seconds | Stops | Locks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Recoverable / synthetic | 845019 | 57,196 | 3/3 | 1 | 114.392 | 129.298 | 0 | 0 |
| Recoverable / empirical | 845019 | 57,196 | 3/3 | 1 | 114.392 | 129.829 | 0 | 0 |
| Missing/deadline / synthetic | 845021 | 1,937 | 0/3 | 0 | 3.874 | 3.538 | 0 | 0 |
| Missing/deadline / empirical | 845021 | 1,937 | 0/3 | 0 | 3.874 | 3.485 | 0 | 0 |

Minimum monitored separation at least 250 mm (reporting cap) in all four.
Each recoverable episode logged one authority transfer, the actual
first-close gripper command override (tick 3459, desired 0, applied 255;
750 physics ticks; actual failure at 6086), worker return at 13750, actual
A2 retry succeeded at tick 15283, A1 and A3 succeeded at 38946 and 56696.
Both human models produced private sampled reference speed factors that
differed (synthetic .52067/.58077 versus empirical .65552/.79411), but actual
outcomes and duration were identical in this test. No performance advantage
was observed. Each blocked episode logged actual authored missing inventory
and absence at tick 0; both terminated precisely at the configured deadline
without dispatching or obtaining completion credit.

Independent after-run checks re-read all four SHA256 envelopes against the
manifest and recomputed each metrics record from its trace; all 242 recorded
replay-frame digests matched. All 171 frozen source, asset and data hashes
and the runner hash were independently rechecked from their actual files.
The original snapshot path is retained. The fatigue scenario preset now
constructs a valid native session with the intended fatigue .75, skill .35.

**Scoped 8C acceptance:** verified for these two predeclared combinations and
two model implementations. The one matched seed within each condition,
limited validated three-task workcell and administrative availability are
limitations. This is not a representative distribution of worker behaviour,
a large-sample comparison, full eight-task robustness under disturbances, or
workplace/industrial safety validation. Reserve independent, larger,
unseen evaluation conditions for Phase 11B; do not optimize models using this
matrix then reuse it as a held-out claim.
