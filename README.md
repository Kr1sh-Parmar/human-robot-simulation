# HRC Lab Studio
Development build 0.1.0. For the latest validated launchers, research procedure and current limitations, start with [Research workstation guide](docs/RESEARCH_WORKSTATION_GUIDE.md) and [STATUS](STATUS.md). Sections below also retain historical development findings; later dated evidence supersedes earlier pending statements. This project is a new native physics research simulator; see PLAN.md and STATUS.md for scope and verified progress. Current development build includes the previous calibration scene, a physical assembly workcell, a contact-based autonomous Panda cover transfer, an articulated human surrogate and independently tested worker/task/decision models. Shared-clock human/robot execution and rational authority decisions are now integrated in a scoped development demo. One complete guarded native assembly episode has passed; safe simultaneous operations and broader robustness remain pending.

## Get started from a fresh checkout (Windows x64)

The source repository includes the MuJoCo simulator, licensed robot meshes and public timing-data records, scenario presets, all launchers, models, tests and retained research evidence. It does not include a virtual environment, binary dependency wheels, private installer prototypes or new run outputs. Use Python 3.12 and a compatible GPU/OpenGL driver. From the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt -r requirements-gymnasium-lock.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps --no-build-isolation
.\.venv\Scripts\python.exe -m hrc_studio validate configs/assembly_collaboration_full.json
.\Launch-FullAssembly.cmd
```

Use `Launch-FullAssembly.cmd` for the complete eight-task reference and the other `Launch-*.cmd` files for individual experiments. See [research workstation guide](docs/RESEARCH_WORKSTATION_GUIDE.md) and [validation report](docs/HRC-Studio-Validation-Report.md). This is development source, not a standalone installer or industrial safety certification. Fresh independent-machine installation, long-duration endurance and final release review remain pending. The example commands require network access to obtain dependencies; the private offline kit is not distributed here. Third-party robot assets and public calibration data retain their original terms and attribution in [provenance](docs/provenance.md). No new license is assigned to the project source by this repository publication.

## Launch
On this Windows development machine, open Launch-Studio.cmd or run:

    .\.venv\Scripts\python.exe -m hrc_studio studio configs/assembly_cover_demo.json

Press Start to execute the cover transfer. The physical state inspector records current stage, contact force, lift and placement error. Open configs/foundation.json for the calibration box, configs/assembly_v1.json for the idle workcell, configs/assembly_obstacle_v1.json for the fixed obstacle, or configs/assembly_human_v1.json for the articulated human scene (standalone physical model, live task execution is not yet wired to that preset). Project > Open project switches between them. The cover demo is a validated nominal transfer, not a complete HRC experiment or general grasp reliability claim.

Headless simulation and project validation:

    .\.venv\Scripts\python.exe -m hrc_studio validate configs/foundation.json
    .\.venv\Scripts\python.exe -m hrc_studio run configs/foundation.json --steps 1000
    .\.venv\Scripts\python.exe -m hrc_studio run configs/foundation.json --steps 1000 --trace foundation-trace.jsonl
    .\.venv\Scripts\python.exe -m pytest -q

The trace output must be a new filename. It contains a config manifest and physical state samples. The project CLI and desktop share the same physics session.

## Collaborative research demo (experimental)

Open Launch-Collaboration.cmd (Windows) or run:

    .\.venv\Scripts\python.exe -m hrc_studio studio configs/assembly_collaboration_demo.json

The real shared workcell includes concurrent execution, an independent safety monitor, task/fixture reservations, delayed physical outcomes, Bayesian performance estimates and rational task/leader selection. The desktop displays active stages, decision, overlap time and protective stops. `assembly_collaboration_sequential.json` disables overlapping operations; `assembly_collaboration_interrupt.json` injects a known interruption. Model selections in project JSON can replace registered allocation, human behaviour and shared/adaptive authority models; authority parameters include transfer cost and hysteresis. Fixed authority modes are available through scene `authority_mode`. Choose either the authority model or scene authority mode, not both.

Run a detailed reproducible episode:

    .\.venv\Scripts\python.exe validation/verify_collaboration.py configs/assembly_collaboration_demo.json validation/results/my_collaboration.json

Current evidence: parallel operation produced 9.680 s genuine overlap before a proximity stop; sequential operation verified A2 then stopped on human/robot proximity. These are negative safety-clearance findings, not successful full assembly. Do not interpret the advisory slowdown as validated actuator control. See STATUS.md and validation/safety_supervisor.md. Only the human A1/A3 and robot A2 recipes are enabled; both the workspace and alternative executor capabilities still need development. Worker timing priors are synthetic and not real human measurements.

## Guarded workspace and physical allocation presets

Open `Launch-Guarded.cmd` or select a project configuration from the Qt Project menu. The guarded scene uses exactly the same 2 ms physics, unchanged 100 mm stop / 200 mm slowdown limits, native Panda home parking, full-arm idle verification and conservative exclusive workspace access. It is sequential by design until a safe concurrent path pair is independently validated. It does not certify industrial safety.

| Preset | Scope |
|---|---|
| `assembly_collaboration_guarded.json` | A1/A2/A3, verified native parking and clearance |
| `assembly_collaboration_expanded.json` | A1–A4, A3 alternative executor, adaptive authority |
| `assembly_collaboration_flexible.json` | A1–A4, both agents eligible for A3/A4; adaptive authority |
| `assembly_collaboration_robot_first.json` | Same flexible action set with fixed robot authority and robot-priority allocation |
| `assembly_collaboration_five_task.json` | Five physically verified tasks A1–A5 (single native seed42 episode) |
| `assembly_collaboration_demo.json` / `assembly_collaboration_sequential.json` | Original negative-control experiments, not guarded |

The five-task preset completed at 110.854 simulated seconds with no protective stops, no pending resource reservations and 241.47 mm minimum observed separation in the seed42 run. It is partial assembly, not the eight-task release. Record complete task/decision/safety evidence using `validation/verify_collaboration.py`. Guarded traces include parking overhead and minimum measured human–robot separation (0.25 m reporting cap). The user-configurable capability expansion flags are explicit to preserve previous experiment conditions. No task receives assembly credit until actual physical checks and dwell pass. A6–A8 remain disabled pending the reachable staging layout and validated installation/inspection sequence.

## Complete guarded assembly (native seed42 verified)

Open `Launch-FullAssembly.cmd` on Windows or load `configs/assembly_collaboration_full.json` in the Qt application. The separate v2 asset moves only retention tabs onto the reachable existing handover pad. Legacy presets use the unchanged v1 asset. All eight tasks completed in one real MuJoCo episode: 196.462 simulated seconds, minimum monitored separation 241.47 mm, zero protective stops and no retained reservations. Evidence: `validation/results/collaboration_full_seed42_20261220.json`. The final inspection uses idealized geometry/contact sensing (not camera vision), and the guarded workspace admits one active motion task at a time; industrial safety, safe simultaneous motion and varied-seed robustness are not established by this nominal run.

## Physical obstacle interruption and recovery

Open `Launch-Intrusion.cmd` for the guarded three-task v1 experiment. A native moving sphere approaches the stationary human torso, enters the unchanged 100 mm stop envelope without contact, and then retreats. At seed42 the robot's first A2 attempt was stopped at tick930 (99.5 mm obstacle gap), reservations safely released at tick931, the safety supervisor permitted resume at tick1083 and the robot retried at tick1100. A2, A1 and A3 completed in the same episode, ending at tick32786; min obstacle gap was 90 mm, no retained reservations. This is an intentionally limited disturbance scenario, not a complete eight-task or certified safety demonstration. Evidence: `validation/results/collaboration_intrusion_seed42_20261220.json`.

## Recreate development environment (Windows, Python 3.12 tested)
Run from this folder in PowerShell:

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
    .\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
    .\.venv\Scripts\python.exe -m pip check

If setuptools fails on a temp directory with literal braces, point TEMP and TMP to a writable workspace-local folder such as .build-tmp before editable installation. No global dependency installation needed. The final offline distributable installer belongs to Phase 11.

## Research materials
See docs/REQUIREMENTS.md, docs/V1_REUSE_INVENTORY.md, docs/provenance.md, docs/scenario-spec.md, validation/acceptance.md and validation/RUNTIME_FEASIBILITY.md. Model assets and source data have provenance manifests. These are synthetic simulation and calibration inputs, not a validated industrial safety system.









## Worker-dependent physical execution and matched research runs (2026-12-20)

`Launch-WorkerPacing.cmd` opens an opt-in guarded three-task scenario with synthetic high initial fatigue and lower skill. The worker model contributes a private bounded movement-reference cap; the native trajectory still executes and coordinator verifies the actual physical result. The independent safety cap always wins when stricter. The sampled human error flag is retained for evaluation but is NOT injected as a physical failure. Legacy presets remain unchanged. Swap the registered `human_behaviour` model or its parameters in the project JSON to experiment with alternative dynamics; the public timing proxy does not validate fatigue or skill.

`validation/run_matched.py` executes a declared matched design: identical base scene, capability mask, worker model, runtime, seed and physics settings with controlled changes to allocation proposal and authority. A trial's trace, outcomes, metrics and source/input manifest are retained atomically. It resumes only when design, runtime and source/asset/data hashes match, and rejects modified trial envelopes. Technical failures are retained as explicit rows. The example is a one-seed, four-task pilot, not a statistical evaluation; policy comparisons at the same seed are not independent human subjects.

    .\.venv\Scripts\python.exe validation/run_matched.py configs/matched_flexible_pilot.json runs/matched-pilot --max-new 1
    .\.venv\Scripts\python.exe validation/run_matched.py configs/matched_flexible_pilot.json runs/matched-pilot

Do not edit source or input assets during a run. Use a separate frozen source/asset/data copy for experiments while development continues. The runner supports parallel worker execution; a hard process kill may leave `.run.lock`, which should only be removed after verifying no runner remains active. No full assembly success is inferred from a scope-limited episode.

## Bounded concurrency and staged transfer (experimental)

`Launch-TailOverlap.cmd` opens the opt-in v2 full assembly configuration with A1 scheduled first and A2 admitted only during the validated final human retreat corridor. The integrated native **A1/A2 checkpoint** passed at tick 20282, with 685 shared command ticks (1.370 s), 43 actual simultaneous wrist/robot joint-displacement ticks, no safety events or retained reservations, and monitored clearance at least 250 mm. This new profile is not yet verified through A3-A8; the guarded full assembly remains the validated full-run reference. All other concurrency patterns stay blocked. The component handover test uses a distinct fixture, not direct simultaneous hand/gripper custody. See `validation/safe_overlap.md`, `validation/staged_handover.md`, and the two native report scripts. General staged-handover admission to the scheduler is pending.

The matched flexible pilot (one seed) completed 4/4 supported tasks in both settings, 80.104 simulated seconds, 0 failures/stops, same minimum monitored clearance. Adaptive authority did not transfer; fixed robot authority transferred once. This is a negative/neutral pilot, not superiority evidence. The high-fatigue physical worker preset completed its three supported tasks in 103.392 simulated seconds; A1/A3 took 44.292/35.492 s. Worker dynamics are synthetic assumptions rather than biomechanical validation. Same frozen-revision cover-transfer robustness: 48/48 nominal trials accepted; the 100-trial gate is still open.

## Parallel experiments and research data exports

`validation/run_matched.py` supports 1–16 process-isolated workers (`--workers 2` recommended initially; single durable writer with digest-checked results). Create `pause.request` in the output run directory to cooperatively stop at a physics-chunk boundary; completed trials remain stored. After the prior runner exits, `--resume` removes the marker, validates the frozen manifest and resumes from unfinished episode seeds. Hard process kills can still leave a stale `.run.lock`; inspect the prior process before removing that lock. All native trials in a design use the same declared base inputs and seed list. Worker count does not vary the trial's configuration.

    .\.venv\Scripts\python.exe validation/run_matched.py configs/matched_allocation_pilot.json runs/allocation-pilot --workers 2
    .\.venv\Scripts\python.exe validation/export_matched.py runs/allocation-pilot runs/allocation-export

Export verifies the manifest and per-trial hashes, writes versioned CSV tables and `paired_analysis.json`, then SHA-256 row/digest manifest. Set `trajectory_interval_ticks` in the experiment design to collect offline physical-state samples; these are NOT policy-visible observations. Standard export does not include private worker model samples; `--include-private` writes them in a separately identified diagnostic JSON. Paired summaries use seed as replication unit, do not impute incomplete times, and give no one-pair confidence interval. Pilot inference remains descriptive.

## ML timing predictor

A versioned supervised NumPy ridge predictor has been trained using verified public worker timing intervals (CW1–3 development, CW4 held out for this fit). See `validation/learning_timing_model_card.md` and `validation/results/timing_ridge_20261221/`. It predicts a recorded timing proxy from causal history, not actual HRC task duration or failure. The held-out MAE was 1.956 s (Bayesian comparator 1.950 s); no ML superiority claim. Policy/simulator integration is a separate acceptance gate. The frozen isolated cover-transfer R05 matrix is now 100/100 with worst 0.703mm target position error; broader collaborative robustness is not established by these isolated robot trials.

## 2026-12-21 physical and rational-policy milestones

`Launch-TailOverlap.cmd`: full nominal v2 assembly passed, 8/8 physical first attempts and terminal recheck in 187.792 simulated seconds. The narrow A1 retreat/A2 start exception was active for 1.370 seconds of shared command ticks, no safety events or open locks. Not unrestricted concurrency. `Launch-Handover.cmd`: separate three-task v1 support-mediated transfer with actual atomic two-executor reservations, safe fixture-based retry and independent final dwell. Both variants preserve the previous guarded control. See `validation/full_tail_native.md` and `validation/staged_handover_integration.md`.

`retry_lookahead` is a replaceable finite-distribution rational allocation policy; native physical obstacle failure and causal redecision checkpoint passed. It never grants future retries without a fresh feasibility mask. The new `duration_observation_mode: successful_only` option excludes failed/truncated duration samples from the completion-time posterior but includes failures in Beta belief; legacy `all_attempts` remains the default. The learned predictor can be declared as a versioned `predictor` model with the embedded trained data-only artifact; it updates human duration moments only from permitted successfully completed observations, using bounded relative transfer, not actual calibrated physical task times. See `configs/assembly_collaboration_ml_predictor.json` and `validation/learning_timing_transfer.md`.

The two-seed native allocation-only pilot held authority fixed robot. Robot-priority completed the four supported tasks in 76.854s vs risk-sensitive 80.104s for both seed42 and43. No failures/stops. This narrow nominal result favors robot priority in completion time; it makes a useful baseline, not a general performance conclusion. Export and paired comparison: `validation/results/matched_allocation_export_20261221`.

`Launch-MLPredictor.cmd` opens the guarded flexible native ML-assisted profile. Real reset checkpoint: A1/A2 physically verified, the delivered A1 outcome changed predicted human duration moments by a factor of 1.01348 and a new feasible A3:human decision was dispatched. This verifies model wiring and causal input, not terminal success or advantage. `Launch-RetryLookahead.cmd` opens the native disturbance profile with the bounded retry-lookahead policy; actual first failure and separately admitted retry verified at early checkpoint.

`Launch-Reassignment.cmd` opens the verified configured early-interruption profile: the robot starts A4, an external stop fails/releases that attempt, the rational risk score changes and A4 is then assigned to the human, who physically finishes it. Four supported tasks complete in 82.662 s, one stop, all locks released. This is actual executor reassignment with fixed robot leadership, not adaptive authority transfer or an arbitrary fault tolerance guarantee. See `validation/rational_reassignment.md`.

## Latest research workflow (2026-12-21)

- Launch-AdaptiveLeadership.cmd: native adaptive authority transfer after a configured interruption; 15/15 trace acceptance checks passed.
- Launch-PPO.cmd: trained experimental PPO policy in the native workcell. Synthetic evaluation did not beat Bayesian expected-loss; formal Gymnasium adapter validated (optional install from requirements-gymnasium-lock.txt).
- Launch-CombinedScenario.cmd: actual first-attempt gripper actuator fault, worker absence/return and observation disturbance in a guarded 3-task workcell.
- Project > project settings edits model/scenario/config drafts and validates them before replacing the current session. Research > matched experiments opens the native worker-process experiment runner. Research > Inject bounded interruption applies a logged simulation-only stop on compatible guarded sequential projects. Save research trace exports a public, unmatched interactive record. Recorded replay and standard live percentile benchmarking are verified.

See STATUS.md for current scoped gates (34/37), actual result filenames and limitations. The model card and path audit are in validation/. No industrial safety certification or empirical human validation is claimed.

### Interactive and learning controls

The speed selector requests a multiplier; under load the desktop bounds physics work per frame without skipping simulation ticks or changing dt, and displays actual simulated/wall time. Manual interruption is available only after tick 300, once per reset in compatible guarded sequential scenes without configured stop, intrusion or tail overlap. Pause, choose Research > Inject bounded interruption, set duration in ticks, then resume/step. The safety supervisor still controls recovery. Save public research trace to retain the interactive event schedule; it is not a frozen matched experiment.

Optional formal RL environment installation:

    .\.venv\Scripts\python.exe -m pip install -r requirements-gymnasium-lock.txt
    .\.venv\Scripts\python.exe validation/verify_gymnasium_adapter.py --help

See validation/gymnasium_adapter.md for actual checker and replay evidence. The RL Gymnasium environment is a synthetic policy training surrogate, not a Gym wrapper around the native robot physics.

The held-out robustness design and actual four native results are documented in validation/robustness_holdout.md. Both worker alternatives recovered from actual actuator failure in the recoverable scenario and correctly terminated the missing-inventory deadline scenario. These results are small scoped acceptance cases, not a population effect estimate.

### Recorded experiment replay

In the Studio choose Research > Recorded experiment replay, then select the folder containing a settled matched-run manifest. For the included acceptance example choose validation/results/replay_native_demo_20261221. Seek/play actual sampled states, inspect events and compare another condition with the same seed. Export bookmarks, CSV and PNG comparison charts. Legacy reports without mocap orientation remain metadata-only. Replay never advances physics and is not a resumable integration checkpoint. The separate robustness runner's 242 poses are verified via CLI (see validation/replay.md); the GUI currently loads matched-run folders.

The consolidated reference acceptance report is validation/reference_matrix_20261221.md (machine-readable results/reference_matrix_20261221.json under validation). The private offline-development distribution is an earlier frozen Windows/Python3.12 snapshot, not a standalone/final release. See release documentation and STATUS.md; rebuild after final regression.

Standard native Qt rendering acceptance: actual complete guarded 3-task episode 33.282 average FPS; 65s probe median33.341FPS, p95 frame interval34.191ms, 640x480, real-time factor0.233 under concurrent load. Initial headless 2000-tick factor0.977. Results in validation/results/desktop_live_full_20261221.json and desktop_live_65s_20261221.json. Offscreen Qt/native rendering, not compositor latency or arbitrary scene performance.


Final 11B engineering pilot: `validation/results/final_evaluation_analysis_20261221/evaluation.md` records all 16 matched native four-task outcomes, two held-out seeds and two condition blocks. All 16 completed, eight observed actuator failures recovered, no protective stops or remaining reservations. Priority was faster than the risk-sensitive variants in both blocks; adaptive authority and risk weighting did not improve makespan in this small pilot. No population inference. Current accepted batches 35/37 as of this pilot; see STATUS for subsequent regression.

Final regression: original 371/371 and separate new 41/41 boundary cases passed, no failures/skips (412 distinct tests). For release limits and complete evidence summary see [HRC Studio validation report](docs/HRC-Studio-Validation-Report.md). The installer is deferred; formal V04/V05 and user review remain unaccepted.
