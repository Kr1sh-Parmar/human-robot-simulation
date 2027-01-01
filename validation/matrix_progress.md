# Grasp acceptance matrix — checkpoint

Date: 2026-12-19. This is the R05 nominal cover-transfer matrix, not independent human subject evidence and not an industrial safety certificate.

## Protocol

Preserved the originally predeclared 100 cases (NumPy design seed 20261218). Each case has a fixed seeded inverse-kinematics branch search and bounded initial cover perturbations of up to 2 mm in X/Y and 1 degree in yaw. Initial conditions are set at tick zero only; subsequent pose change is integrated by MuJoCo with contact/friction and robot controls. Cover success requires controller completion, measured target position error <=10 mm, orientation error <=5 degrees, at least 250 stable 2 ms ticks and verified lift >=60 mm. The complete gate is at least 95 of 100; any partial shard is explicitly insufficient.

The original six-case evidence in results/cover_transfer_pilot.json remains unchanged. This improved matrix is a new run against an isolated project source snapshot, taken after the shared-tick robot API changes were written. This prevents running processes from importing a cross-agent mix of source revisions. Full source hashes (all Python package files), scene hash, Python/MuJoCo/NumPy version and exact case inputs are embedded in the result JSON. The robot-specific code used in this run has hashes:

- manipulation.py: 5339730f191f7d82c2be4ba05e15949db9d80e2ec7fdb652032a97a036755cfd
- motion.py: bfc7a71bfd2db4654c1e9e1246b60a413537be572f66b1cce9f1522e1772c4cf
- ik.py: 75e2e8b029c0f5687cd1a61454426d22f64c3502e3ede1746d86679c82323ee6

## Reproducibility

From the Studio root, point PYTHONPATH to the frozen source package directory (the current run used C:\HRC\tmp\hrc_matrix_source_20261219). The shell command below uses PowerShell and the existing virtual environment.

    $env:PYTHONPATH='C:\HRC\tmp\hrc_matrix_source_20261219'
    $env:OPENBLAS_NUM_THREADS='1'
    .\.venv\Scripts\python.exe validation/verify_manipulation.py --start 0 --count 12 --workers 3 --output validation/results/cover_transfer_matrix_20261219_00_11.json

Output is written atomically after each completed case. All completed cases, including exceptions, retain their original trial ID and result, and the final report marks whether every requested case has finished. A subsequent run can use a disjoint range. Merge only shards whose source, model and runtime hashes and design match:

    .\.venv\Scripts\python.exe validation/merge_manipulation_matrix.py <shard1> <shard2> --output <new-report>

Merge validates trial IDs, exact inputs, provenance, acceptance flags and duplicate absence. It never inflates the gate from a partial shard. Partial merge and overlapping-shard rejection were tested.

## Current evidence

- Original pilot (superseded controller revision): 4/6 physical successes, two planner refusals. Retained for audit.
- Shared-clock snapshot (this run): 12/12 accepted across the first 12 fixed cases, including both previously rejected cases. Total wall time 146.82 s with 3 workers (concurrent development workload). Max position error 0.5613 mm; max orientation error 0.04293 degrees; minimum lift 77.015 mm; terminal tick range 8668–9490. All 12 cases met physical acceptance. Source and input hashes identify this as one particular controller revision.
- No full 100-case release gate achieved yet. Other assembly parts, dynamic human presence and concurrent robot operation need separate physical tests.

## Fault injection

A separate script validation/verify_manipulation_faults.py applies Cartesian forces to the cover at the center of mass during transport and during final settling, with no pose/velocity rewrites. It records force, onset, position samples, contact forces, terminal reason and finite-state check. This is a controlled simulation perturbation; it is not a validated real-world disturbance magnitude. The outcome file is results/cover_faults_20261219.json. Transport force (8,0,-2) N at tick 5325 was detected at tick 5355 (60 ms) as payload dropped below carry height. Settling force (6,0,4) N at tick 9008 was detected at tick 9793 as unexpected world contact after the cover was ejected beyond the workcell; this is failure classification, not safe object containment. Both cases preserved finite MuJoCo state and refused completion. Blocked release and unreachable goals remain separate cases. A supplementary moderate settling perturbation is recorded in results/cover_fault_moderate_settle_20261219.json: force (1.5,0,1.5) N for 40 ticks at 9008; the controller recovered and completed at tick 9349 with 3.82 mm placement error, 250 stable ticks, 78.69 mm lift and finite state. The generic fault-script acceptance_pass is false because no fault-stop occurred; this case is instead a successful physical recovery. No broad containment or disturbance tolerance claims are justified by this single run.


## 2026-12-20 - matched later-controller snapshot, trials 0-23

The prior 12/12 shard on trials 12-23 (results/cover_transfer_matrix_current_20261219_12_23.json) was resumed against its exact frozen package/asset tree in C:\HRC\tmp\hrc_matrix_current_20261219. This is not the earlier shared-clock snapshot above; do not pool the two controller revisions. Before and after the run all 132 files listed in results/cover_transfer_matrix_current_20261219_snapshot_manifest.json matched their SHA-256 digests. The tree also contains two unrelated files excluded from that manifest (human/README.md and physics/assets/drop_box.xml) that are not used by the cover-transfer matrix. The runtime versions and exact complete package source-hash map, scene digest, design seed and 100 fixed inputs all matched the prior shard; the validator and merge-script hashes are included in the manifest.

Replay from the Studio root:

    $env:PYTHONPATH='C:\HRC\tmp\hrc_matrix_current_20261219'
    $env:OPENBLAS_NUM_THREADS='1'
    $env:OMP_NUM_THREADS='1'
    $env:MKL_NUM_THREADS='1'
    .\.venv\Scripts\python.exe C:\HRC\tmp\hrc_matrix_current_20261219\validation\verify_manipulation.py --start 0 --count 12 --workers 2 --output validation/results/cover_transfer_matrix_current_20261220_00_11.json
    .\.venv\Scripts\python.exe C:\HRC\tmp\hrc_matrix_current_20261219\validation\merge_manipulation_matrix.py validation/results/cover_transfer_matrix_current_20261220_00_11.json validation/results/cover_transfer_matrix_current_20261219_12_23.json --output validation/results/cover_transfer_matrix_current_20261220_00_23.json

New shard (0-11) 12/12 physical acceptances in 140.112 s wall time, with previous shard (12-23) 12/12 in 111.110 s. Exact-match merged report: 24/24 accepted, maximum position error 0.56122 mm, maximum angle error 0.055256 degrees, minimum lift 77.01513 mm, terminal ticks 8656-9490. No failed or exception rows in these disjoint shards; the original pilot failure evidence and prior-revision results remain unchanged. Two shard files retain per-trial inputs, state, events, timing and provenance. Merged report's run_complete=False and release_100_trial_gate=False. The remaining 76 fixed cases have not been tested on this revision: no statistical or 100-case acceptance claim.

## 2026-12-20 - frozen snapshot extension, trials 24-35

Reused the exact frozen C:\HRC\tmp\hrc_matrix_current_20261219 snapshot, environment and 100-case design from the preceding matched merge. All 132 source/asset/validator files in the snapshot SHA-256 manifest matched before and after the run. Two worker processes, one BLAS/OpenMP/MKL thread each; command from the Studio root:

    $env:PYTHONPATH='C:\HRC\tmp\hrc_matrix_current_20261219'
    $env:OPENBLAS_NUM_THREADS='1'
    $env:OMP_NUM_THREADS='1'
    $env:MKL_NUM_THREADS='1'
    .\.venv\Scripts\python.exe C:\HRC\tmp\hrc_matrix_current_20261219\validation\verify_manipulation.py --start 24 --count 12 --workers 2 --output validation/results/cover_transfer_matrix_current_20261220_24_35.json
    .\.venv\Scripts\python.exe C:\HRC\tmp\hrc_matrix_current_20261219\validation\merge_manipulation_matrix.py validation/results/cover_transfer_matrix_current_20261220_00_11.json validation/results/cover_transfer_matrix_current_20261219_12_23.json validation/results/cover_transfer_matrix_current_20261220_24_35.json --output validation/results/cover_transfer_matrix_current_20261220_00_35.json

This shard: 12/12 accepted, 106.982 s wall time, maximum position error 0.569600 mm, maximum orientation 0.050538 degrees, minimum lift 77.581278 mm, terminal ticks 8779-9479. Matching three-shard merge: **36/36 accepted**, max position error 0.569600 mm, max angle error 0.055256 degrees, minimum physical lift 77.015126 mm, terminal ticks 8656-9490. No failed or exception rows in the 36 matched trials. The original pilot failures and prior-revision shard remain separate. No 100-case release gate: `run_complete=False` and `release_100_trial_gate=False` on the merged report; 64 cases remain. These are nominal isolated cover transfers in the baseline robot-only scene, not tests of a new shared layout or concurrent operation. The current project was checked against 98 manifest entries for core, physics, robot and Panda assets/baseline XML; only `robot/execution.py` (composite execution) differed at that time. `robot/manipulation.py`, `robot/motion.py`, `robot/ik.py`, all other checked files matched. Exact frozen-source provenance still applies; do not pool results from other revisions.

## 2026-12-20 - frozen snapshot extension, trials 36-47

Repeated the same frozen-snapshot protocol with two workers from the same project root and thread environment. All 132 manifest entries reverified unchanged at completion. Commands (with environment variables set as above):

    .\.venv\Scripts\python.exe C:\HRC\tmp\hrc_matrix_current_20261219\validation\verify_manipulation.py --start 36 --count 12 --workers 2 --output validation/results/cover_transfer_matrix_current_20261220_36_47.json
    .\.venv\Scripts\python.exe C:\HRC\tmp\hrc_matrix_current_20261219\validation\merge_manipulation_matrix.py validation/results/cover_transfer_matrix_current_20261220_00_11.json validation/results/cover_transfer_matrix_current_20261219_12_23.json validation/results/cover_transfer_matrix_current_20261220_24_35.json validation/results/cover_transfer_matrix_current_20261220_36_47.json --output validation/results/cover_transfer_matrix_current_20261220_00_47.json

New shard 12/12 accepted, elapsed wall time 185.956 s (parallel development workload), max position error 0.702900 mm, max orientation 0.055309 degrees, min lift 76.455896 mm, ticks 8770-9469. All four exact-match shards now **48/48 accepted**, max position error 0.702900 mm, max angle 0.055309 degrees, min lift 76.455896 mm, terminal tick range 8656-9490. All 48 had physical acceptance; no failures or exceptions in these particular nominal trials. Prior revisions' failure evidence remains retained. Latest canonical partial merged report is `results/cover_transfer_matrix_current_20261220_00_47.json`: `run_complete=False`, `release_100_trial_gate=False`, 52 planned cases (48-99) not yet run. It is the same isolated cover-transfer design, not a test of other tasks, disturbances or full human-robot concurrency. Full 100-trial acceptance remains pending.

## 2026-12-21 - frozen snapshot extension, trials 48-59

Reused the exact frozen C:\HRC\tmp\hrc_matrix_current_20261219 package, scene and 100-case design. All 132 SHA-256 manifest entries verified before and after the run; Python/MuJoCo/NumPy and exact source/scene/design identity match the earlier shards. Four worker processes, one BLAS/OpenMP/MKL thread each:

    $env:PYTHONPATH='C:\HRC\tmp\hrc_matrix_current_20261219'
    $env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
    .\.venv\Scripts\python.exe C:\HRC\tmp\hrc_matrix_current_20261219\validation\verify_manipulation.py --start 48 --count 12 --workers 4 --output validation/results/cover_transfer_matrix_current_20261221_48_59.json
    .\.venv\Scripts\python.exe C:\HRC\tmp\hrc_matrix_current_20261219\validation\merge_manipulation_matrix.py validation/results/cover_transfer_matrix_current_20261220_00_11.json validation/results/cover_transfer_matrix_current_20261219_12_23.json validation/results/cover_transfer_matrix_current_20261220_24_35.json validation/results/cover_transfer_matrix_current_20261220_36_47.json validation/results/cover_transfer_matrix_current_20261221_48_59.json --output validation/results/cover_transfer_matrix_current_20261221_00_59.json

New shard: 12/12 accepted, 66.342 s wall time, maximum position error 0.562410 mm, max angle 0.037868 degrees, min lift 77.419923 mm, terminal ticks 8900-9463. Matched five-shard merge: **60/60 accepted**, maximum placement error 0.702900 mm, maximum orientation error 0.055309 degrees, minimum lift 76.455896 mm, terminal ticks 8656-9490. Canonical partial merged report `results/cover_transfer_matrix_current_20261221_00_59.json`; `run_complete=False`, `release_100_trial_gate=False` with 40 untested cases. Nominal isolated cover transfers only; previous controller revision failures retained and not pooled.

## 2026-12-21 - frozen snapshot extension, trials 60-71

Same verified 132-file snapshot, design seed, versions and four-worker process pool; 132 hashes reverified on completion. Run identical command as above with `--start 60 --count 12 --output validation/results/cover_transfer_matrix_current_20261221_60_71.json`, then merge original five shards plus `cover_transfer_matrix_current_20261221_60_71.json` with the frozen merger to `validation/results/cover_transfer_matrix_current_20261221_00_71.json`.

New shard: 12/12 accepted, 64.983 s wall time, maximum placement error 0.551220 mm, maximum orientation 0.056833 degrees, minimum lift 76.337586 mm, terminal ticks 8517-9483. Matching six-shard aggregate: **72/72 accepted**, max position error 0.702900 mm, max orientation 0.056833 degrees, min lift 76.337586 mm, terminal ticks 8517-9490. Aggregate `run_complete=False`, `release_100_trial_gate=False` (28 planned cases remain). Results report the nominal robot-only cover transfer acceptance, not the entire assembly nor system safety certification.

## 2026-12-21 - frozen snapshot extension, trials 72-83

Same 132 manifest entries verified unchanged, same Python/MuJoCo/NumPy, seed, design and four-worker process pool. Run same command with `--start 72 --count 12 --output validation/results/cover_transfer_matrix_current_20261221_72_83.json`; append this shard to the six original shards and merge with frozen script into `validation/results/cover_transfer_matrix_current_20261221_00_83.json`.

New shard: 12/12 accepted, 79.306 s wall time, maximum placement error 0.609623 mm, maximum orientation 0.045124 degrees, minimum lift 77.038211 mm, terminal ticks 8969-9523. Matching seven-shard aggregate: **84/84 accepted**, max position error 0.702900 mm, max angle 0.056833 degrees, min lift 76.337586 mm, terminal ticks 8517-9523. Gate remains false; final 16 cases running separately against the same frozen snapshot.

## 2026-12-21 - completed 100-case R05 matrix (trials 84-99, full matched merge)

Final sixteen trials used identical frozen snapshot/BLAS settings and four workers. This shard overlapped the 72-83 shard's process lifetime (separate workers, distinct seeds and output files). All 132 frozen-manifest checks passed at completion; merger independently checked the runtime/productive source and scene identity, design/seed, unique trial IDs, exact case perturbations, and physical acceptance predicate for every row. Reproduction (in PowerShell from Studio root, environment variables as above):

    .\.venv\Scripts\python.exe C:\HRC\tmp\hrc_matrix_current_20261219\validation\verify_manipulation.py --start 84 --count 16 --workers 4 --output validation/results/cover_transfer_matrix_current_20261221_84_99.json
    .\.venv\Scripts\python.exe C:\HRC\tmp\hrc_matrix_current_20261219\validation\merge_manipulation_matrix.py validation/results/cover_transfer_matrix_current_20261220_00_11.json validation/results/cover_transfer_matrix_current_20261219_12_23.json validation/results/cover_transfer_matrix_current_20261220_24_35.json validation/results/cover_transfer_matrix_current_20261220_36_47.json validation/results/cover_transfer_matrix_current_20261221_48_59.json validation/results/cover_transfer_matrix_current_20261221_60_71.json validation/results/cover_transfer_matrix_current_20261221_72_83.json validation/results/cover_transfer_matrix_current_20261221_84_99.json --output validation/results/cover_transfer_matrix_current_20261221_00_99.json

Final shard: 16/16 accepted, elapsed 122.704 s wall time with parallel development workload, maximum placement error 0.539090 mm, max orientation 0.065410 degrees, minimum lift 76.780660 mm, terminal ticks 8914-9489. **Full matched frozen-revision R05 matrix: 100/100 accepted; 100-case gate PASSES** (`run_complete=True`, `release_100_trial_gate=True`) against the pre-registered 95/100 threshold. Worst position error 0.702900 mm (10 mm acceptance threshold), worst orientation error 0.065410 degrees (5-degree threshold), minimum lift 76.337586 mm (60 mm threshold); every row independently confirms at least 250 consecutive stable support ticks. Terminal tick range 8517-9523. Final canonical report `results/cover_transfer_matrix_current_20261221_00_99.json` retains all 100 preselected inputs, states, events, exact matching identity and eight shard references. No failures or exception rows in this particular matrix. Old controller-revision pilot failures are retained separately, not erased or combined with the frozen snapshot. The controller nominal robot-only cover transfer, scene, and bounded initial perturbations are all that R05 measures; this does not establish full assembly reliability, handover/concurrency robustness, safety certification, arbitrary variation or population/generalization beyond the fixed design. Any relevant change to `manipulation.py`, `motion.py`, `ik.py`, scene or asset/controller dependencies requires scoped revalidation. Full simulator release still requires all other gates independently.

Current workspace targeted dependency comparison: 97 of 98 frozen manifest entries covering Panda assets, baseline scene, core, physics and robot Python modules match; sole mismatch remains `hrc_studio/robot/execution.py` (composite assembly execution outside the measured isolated `CoverTransfer` controller). The result remains labelled exact frozen-snapshot proof and does not silently claim current whole-package identity.
