# Recorded native replay acceptance (2026-12-21)

Replay is a display-only research tool. A trajectory-enabled matched experiment
records timestamps, qpos/qvel, mocap positions AND orientations, body
transforms, active equality constraints, contact counts, actual task status and
leader, and cumulative minimum clearance. Each new sample carries a SHA256
digest; the trial envelope and immutable design manifest also bind the trace.
Terminal state checksum and the sampled endpoint are independently reconciled.

Open the recorded-replay dialog from the Studio Research menu and select the
settled matched-run folder, not a CSV. Use a condition and seed selector,
seek/play by recorded sample, inspect events at their original ticks, select a
same-seed comparison and view both sampled poses. The compared sample is at
or before the primary timeline tick and its own actual tick is displayed.
No interpolated geometry or completion, no controller dispatch, no physics
step, no replay-as-resumable-checkpoint API. The renderer compiles the recorded
XML and meshes after verifying original asset hashes and native MuJoCo version;
it derives transforms with mj_forward and refuses discrepancies above 1e-8 or
a wrong contact count. Replay need not import original decision-policy source.
Its recorded source identities remain in the manifest. Private human model
internals are not surfaced in the dialog.

Bookmarks identify an exact trial, tick, and state hash; their JSON import
checks the source manifest and every referenced sample. Exports include
sampled-state CSV and labeled PNG chart; charts plot actual samples rather
than lines interpolating unrecorded intervals. Existing pre-pose recordings
still support timelines, events, comparison charts and bookmarks, but are
explicitly refused for 3D geometry because they omit mocap quaternions.
No video encoder is shipped. Replay does not recalculate original safety or
contact-force evidence and is not a full integration checkpoint.

## Reproduction

From the project root, use new result filenames rather than overwrite prior
acceptance:

    .\.venv\Scripts\python.exe validation/run_matched.py configs/matched_replay_demo.json runs/replay-demo --workers 2
    .\.venv\Scripts\python.exe validation/verify_replay.py runs/replay-demo runs/replay-demo-verification.json
    .\.venv\Scripts\python.exe -m pytest -q tests/test_replay.py tests/test_experiment_export.py

Durable run validation/results/replay_native_demo_20261221, verification
validation/results/replay_native_acceptance_20261221.json: both seed42 trials
recorded 10 actual frames each at 0,100,...,800,802 ticks with changing human
mocap rotations. 20/20 reconstructed poses, maximum body position error
0.0 m and quaternion component error 0.0; exact qpos/qvel/mocap positions and
original contact counts. These are deliberately early-censored A1 assembly
prefixes (1.604 simulated seconds), not successful physical episodes or policy
comparison conclusions; both report two outstanding reservations at the hard
horizon cutting live A1 work, retained as an explicit release issue.

Dedicated independent robustness runner uses a different manifest schema, so
its trials can be verified via the CLI but not opened directly in this UI:

    .\.venv\Scripts\python.exe validation/verify_replay.py validation/results/robustness_holdout_20261221 validation/results/another_verification.json --robustness

Actual validation/results/replay_robustness_acceptance_20261221.json:
242/242 stored poses across four held-out trial files, including both
57,196-tick recoverable physical episodes with 116 samples each. All positional
and orientation reconstruction errors 0.0; all joint states and measured
contact counts equal. Both 1937-tick deadline cases had five samples each,
unchanged human mocap orientation as expected. The acceptance script validates
the distinct runner file hash and regenerated design, trial envelope and
metrics before playback.

Targeted test run: 9 passed in 11.51 s (replay plus experiment export).
Includes actual native two-trial trajectory, exact state checks, altered pose
rejection even after sample rehash, corrupted trial envelope rejection, asset
hash rejection, real offscreen Qt dual viewport, backwards seek, bookmarks
round trip and corruption refusal, PNG/CSV file verification, older-format
metadata path. Separately loaded six actual older sensitivity trials from
matched_risk_sensitivity_20261221 (43 samples in each). No performance
or safety validation beyond measured/referenced results is implied.
