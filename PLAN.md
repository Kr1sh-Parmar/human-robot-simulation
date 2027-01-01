# HRC Lab Studio 2.0 — Development plan
Plan version 1.0 | 2026-12-18 | See STATUS.md for live progress.

## 1. Mission
Build a finished, standalone, offline-capable research simulator for rational decision-making in human–robot collaboration. One articulated human worker and one collaborative robot share a configurable industrial assembly cell, with 3D rigid-body dynamics, physical grasps and placements, collision-aware motion and closed-loop decisions. Study who executes a task, who leads, when authority changes, and how uncertainty and risk influence collaboration. Preserve the existing C:\HRC\hrc-lab v1.0 as a separate analytical baseline.

Research question: under what conditions does uncertainty-aware, risk-sensitive adaptive leadership and task allocation improve team outcomes relative to fixed and adaptive baselines? Novelty and the final proposed algorithm require literature review and experiments. The simulator must be capable of falsifying the proposed approach.

## 2. Scope
| Required | Boundary |
|---|---|
| One realistic 3D assembly workcell, configurable objects, fixtures, gravity, mass, inertia, friction and contacts | No general factory CAD or photorealistic rendering requirement |
| One licensed articulated collaborative arm, gripper, joint/actuator limits, planning, physical manipulation, recovery | No real hardware control; extra robots via future adapters |
| One articulated human, collision-aware IK/animation, reach constraints, grasp/place/handover, behavioural models | Kinematic human surrogate; no full biomechanics or certified human force estimates |
| Task DAG, resource locks, shared zones, precedence, disturbances, failure and recovery | One human/one robot is the validated release configuration |
| Separate leadership and executor decisions, uncertainty, risk, alternatives, observed feedback | No access to hidden states or future random draws |
| Bayesian estimation, ML predictor, trained RL benchmark, extensible model plugins | DL only where justified by data and hypothesis |
| Automated experiments, versioned datasets, validation, replay, analytics | Public empirical calibration where possible; synthetic outcomes do not establish real-world validity |
| Professional standalone Windows UI, offline distribution, docs | No commercial deployment platform |

## 3. Technical architecture
Preferred stack subject to Phase 0 evidence: Python, MuJoCo (MJCF), licensed Franka Panda or equivalent collaborative robot, PySide6/Qt, native 3D rendering, NumPy/SciPy, scikit-learn, optional PyTorch/Gymnasium/Stable-Baselines3, JSON/CSV/Parquet, Pytest and documented native packaging. Select exact pinned compatible versions after probing. Benchmark MuJoCo first; if genuinely unsuitable, document evidence and evaluate alternatives. Keep one authoritative physics runtime for headless and rendered runs. Use a synchronized native viewer if Qt embedding cannot be validated.

Planned package structure (create as implemented):
- src/hrc_studio/core — clocks, seeds, orchestration, state
- physics/, robot/, human/ — engine adapter, motion, manipulation, behaviour
- task/, observation/, decision/ — graph, resources, observations, beliefs, allocation, authority, safety
- learning/, experiments/, recording/, ui/ — predictors, RL, sweeps, storage, replay, desktop
- assets/, configs/, data/ — licensed models, scenarios, data provenance
- tests/, validation/, docs/, examples/, release/ — verification, scientific protocols, manuals, distribution
- pyproject.toml, locked dependencies, README.md and ignored generated output

### Stable replaceable contracts
| Contract | Responsibility |
|---|---|
| PhysicsBackend | reset, fixed step, snapshot, contacts, joints and world state |
| MotionController | plan, validate, execute, interrupt and recover |
| HumanMotion | reach, geometry, motion and object interaction |
| HumanBehaviourModel | latent transitions and behavioural stochastic outcomes |
| ObservationModel | permitted noisy/delayed observations |
| BeliefEstimator | causal update and probabilistic performance forecasts |
| TaskGraph/Verifier | preconditions, reservations, physical postconditions and retries |
| AllocationPolicy | choose among feasible tasks/executors |
| AuthorityPolicy | select decision leader independently of executor |
| SafetySupervisor | enforce simulated constraints independently of objective |
| Recorder/Metric | schema-versioned events, states, outcomes and measurements |
| ExperimentRunner | frozen specs, resume, aggregate, export, manifests |
| Config/Scene | declarative versioned units, assets, settings and model IDs |

Use typed interfaces and registries; plugins declare ID/version, schema, dependencies, required observations, applicable tasks and output units. Provide replacement-model examples. Configurable parameters and selected model implementations can be changed without editing the kernel. Imported configurations are data only, with explicit trusted plugin installation. Invalid configurations fail early. Separate physical truth, latent states, observations, beliefs, candidate actions, selected/executed action and realised outcome. Isolate random streams by domain and task/attempt key. Never expose entire world state or hidden future draws to ordinary policies. Explicitly record model versions, configuration, dependency and input hashes.

### Closed-loop sequence
1. Reset physical scene, agents, task graph and named RNG streams.
2. Advance fixed physics timestep; controller tracks planned trajectory; verify physical/task predicates.
3. Update human latent states and generate permissible observations; update beliefs.
4. On decision trigger, enumerate feasible task/executor/authority choices and score alternatives; record reasons and dispatch.
5. Monitor separation, collisions, progress; stop/replan/reassign after observed issues.
6. Record state and events; terminate at verified success or bounded failure.

Triggers: task availability/completion, interrupted worker, grasp failure, timeout, new observations, protective stop and authority change. Bounded decision cadence and switching hysteresis prevent oscillation. Simulation time independent of rendering/wall clock; pause and single stepping preserve outcomes. No task receives credit just because animation time elapsed.

### Rational decision framework
Start with constrained minimization of expected normalized team loss plus configurable tail risk (CVaR) and authority switching cost. Define units, normalization, weights, risk, horizons, thresholds and tie-breaking explicitly. Feasibility/safety before scoring; report expected and realized objective components separately. Compare exhaustive small cases for the specified horizon. Baselines: random feasible, human-first, robot-first, fastest eligible, expected utility, fixed human/robot authority, Bayesian risk-aware, adaptive authority, learned PPO and ML-assisted rational policy. Map v1 policies where meaningful. Equalize feasible actions, inputs and evaluation criteria; full-information oracle only in a named reference condition. Factorially vary allocation and authority independently.

## 3A. Clearance remediation and layout versioning (2026-12-19)
Native simultaneous and unparked sequential runs crossed the frozen 0.10 m stop threshold. Introduce a separate opt-in guarded workspace condition with physical robot park verification, full-arm human idle proof and exclusive shared-volume admission through verification/recovery. Always retain the 0.10/0.20 m stop/slow thresholds and replayable original presets. This is a verified partial sequence and conservative workcell condition, not a replacement for the planned safe-concurrency gate. Compare policies only with identical capability masks, admission rules, scene versions and seed sets.

Fixed human stance creates a genuine reach constraint for tabs and inserts. Next design batch will evaluate a separate reachable fixture layout version (or explicitly model bounded posture/stance movement), keep human reach limits fixed, and revalidate all affected paths. Do not modify the baseline scene/trace in place or simulate a transfer with part teleportation. A6-A8 remain gated until physical predicates, safe recovery, and complete episode evidence pass.

### 2026-12-20 continuation evidence
The v2 layout retains the original human reach and relocates only the two tabs onto the existing front handover pad; one complete guarded A1-A8 seed42 run passed (196.462 simulated s), plus a separate guarded v1 physical obstacle interruption/retry run. The scope-limited v1 conditions remain intact for reproducibility. Safe overlapping missions, explicit human-robot staged handover, variation and full matrix reliability remain gates; a synthetic geometry/contact inspection is not vision validation. Policy comparison next must use matched v2 capability mask, scenario and seed conditions rather than comparing these different scope/layout presets.
### 2026-12-20 worker-linked and matched-run extension

Opt-in guarded worker pacing maps private sampled duration to a bounded physical motion cap, preserving independent safety and actual completion. A matched sequential experiment runner freezes base scene/seeds, changes only allocation/authority, stores hashed provenance and per-trial checkpoints. Parallel runner and controlled multi-seed analytics remain gates; this extension preserves legacy presets. Synthetic error flags are retained privately, not injected as physical failures.

### 2026-12-21 narrow overlap and staged handover evidence

Native A1 retreat/A2 staging overlap verified independently and in the opt-in scheduler checkpoint with unchanged stop threshold and actual simultaneous displacement. A separate fixture-mediated A3 human-to-robot transfer passed with support dwell and ledger checks. Neither establishes unrestricted concurrency, direct hand exchange or complete tail-overlap assembly; maintain the guarded control preset. Worker pacing and one-seed matched pilot have measured evidence. The 100-case cover matrix now has 48 exact matching accepts; do not release on partial evidence.

### 2026-12-21 measured gates and research extensions

R05 frozen 100/100 cover matrix accepted; remaining physical path and collaborative robustness separate. Full bounded v2 tail assembly passed 8/8, and a distinct 3-task scheduler profile atomically reserves both executors for support-mediated transfer. Bounded two-attempt risk lookahead, native failure/redecision and successful-duration-only sensitivity preserve legacy defaults. Phase 7A grouped causal public timing regression accepted; opt-in ML transfer is a bounded synthetic proxy adjustment, not empirical simulator time. Native sequential/parallel parity, pause/resume and checked relational/physical trajectory exports satisfy 9A/9B in tested scope. Two-seed matched allocation pilot measured a negative nominal result for risk versus robot priority; retain this and test varied disturbances before scientific comparison.

The opt-in ML predictor native checkpoint made a causal A3 decision after actual A1 success. A deliberately configured early A4 external interruption physically failed/released the robot attempt, changed public risk scores and admitted a successful human retry; fixed robot authority stayed unchanged. Scope 4A/5C/7B acceptance evidenced, broader physical robustness and learning/authority research remain open. Preserve this exact scenario and cost settings for reproducibility.

## 4. Phase-by-phase roadmap
A batch requires implementation, tests, integration when relevant and STATUS.md update. Phase gates must show evidence. Proposed numerical targets below freeze in Phase 0 after hardware/reference checks; subsequent changes require recorded justification. No phase is marked verified on the basis of scaffolding or skipped tests.

### Phase 0 — Research and feasibility
| Batch | Work | Verification |
|---|---|---|
| 0A | Review v1 architecture, literature notes, data and requirements; identify reusable modules and constraints | Requirements traceability and baseline inventory; empirical/synthetic distinction |
| 0B | Probe Python, dependencies, CPU/RAM/GPU/disk, graphics; test minimal MuJoCo and Qt | Real import, physics step, render and measured benchmark; dependency decision record |
| 0C | Audit asset/data licenses, robot specs and public calibration sources; freeze workcell, tasks, metrics and tolerances | Provenance ledger, scenario specification, scientific protocol, acceptance matrix |
Gate: engine runs and renders on available target; evidence-backed technology choice; assets and data provenance reviewed. Distinguish verified headless work from pending target hardware tests.

### Phase 1 — Foundation and contracts
| Batch | Work | Verification |
|---|---|---|
| 1A | Package, dependency lock, test harness, CLI, config schema/migrations | Fresh install and smoke test |
| 1B | Clock, named random streams, event/state/observation schemas, interfaces | Determinism, serialization and hidden-state isolation tests |
| 1C | Desktop shell, project save/open, renderer connection, logs and headless runner | Native window, pause/reset/step, shared-kernel trace |
Gate: both entrypoints run the same seeded minimal scene and reject invalid configs.

### Phase 2 — 3D workcell physics
| Batch | Work | Verification |
|---|---|---|
| 2A | Scale-correct cell, bins, fixtures, components, collision and visual meshes, lighting | Metre/kg/second units, geometry checks and asset provenance |
| 2B | Mass, inertia, friction, gravity, dynamic bodies, contacts and constraints | Analytical free fall, sliding, stable resting and timestep convergence |
| 2C | Interactive camera, object inspector, configurable layout and variants | Live 3D view and headless/rendered parity |
Gate: initial free-fall and sliding error targets 2%/5%; stable resting, finite state, no unexplained overlaps, convergence at finer timesteps.

### Phase 3 — Robot and physical manipulation
| Batch | Work | Verification |
|---|---|---|
| 3A | Import licensed robot/gripper; check joint/actuator limits, dimensions and FK | Trusted reference pose comparisons and limits |
| 3B | IK, collision-aware joint-space planning, trajectory timing/control, cancel and replan | Reachability, path clearance and tracking tests |
| 3C | Contact grasp, lift, carry, release; verify pose/settling; slip/drop recovery | Repeated physical pick/place, failure fixtures, no hidden teleportation |
Gate: initial ≥95% nominal success in 100 fixed trials with placement within 10 mm/5 degrees; failures classified. Disclose and validate any grasp approximation separately.

### Phase 4 — Human physical and behavioural models
| Batch | Work | Verification |
|---|---|---|
| 4A | Articulated collision surrogate, reach/JL constraints, IK, grasp/place and handover readiness | Reach/geometry test, physical component interactions, motion traces |
| 4B | Replaceable duration, skill, availability, fatigue/workload and error processes; public-data fitting pipeline | Parameter sources, units, ranges, model assumptions and alternatives |
| 4C | Partial observations, noise/delay/missingness, causal forecasts and held-out worker tests | Leakage tests, baseline prediction error, uncertainty calibration |
Gate: nominal human operation physically interacts with component, state boundary holds; empirical timing distinguished from synthetic psychological state.

### Phase 5 — Integrated collaborative assembly
| Batch | Work | Verification |
|---|---|---|
| 5A | Assembly DAG, capability rules, fixture/zone reservations, placement and inspection predicates | Dependencies, resource locks and explicit postconditions |
| 5B | Concurrent execution, shared fixtures, synchronized handover, failures, bounded retries | Both agents complete nominal assembly; no premature completion or duplicate ownership |
| 5C | Dynamic physical feedback, safety supervisor, stop/resume, lock release, deadlock mitigation | Obstacle/interruption injection, real stop/replan/reassign, termination test |
Gate: end-to-end success and recovery; impossible jobs terminate with explicit causes. Safety is simulated, never certified.

### Phase 6 — Rational decision-making and authority
| Batch | Work | Verification |
|---|---|---|
| 6A | Baseline allocation and authority plugins; feasible alternatives; restricted observations | Hand-calculated cases, same constraints across policies |
| 6B | Bayesian beliefs, expected utility, CVaR, lookahead and independent score checks | Exact small cases, fractional tail mass, deterministic ties, causal belief updates |
| 6C | Human proposals, fixed/shared/adaptive lead, disagreement, transfer cost, hysteresis and explanations | Controlled leader/executor combinations, switching/no switching, rejection and candidate traces |
Gate: physical failure results in a subsequent rational decision from observations; all tested disallowed actions rejected; small cases agree with reference enumeration.

### Phase 7 — Learning and interchangeable models
| Batch | Work | Verification |
|---|---|---|
| 7A | Data adapter, grouped/temporal splits, preprocessing, regression/probability baselines | Reproducible splits, held-out evaluation and model cards |
| 7B | Integrate learned predictor with rational engine; version and reload models | Reload prediction parity, leakage check and replacement-model demonstration |
| 7C | Gymnasium interface, feasible action handling, documented reward; train/evaluate PPO | Seeded training logs, checkpoint, independent evaluation; no bypass of safety |
Gate: swap two predictors and two policies without editing kernel; evaluate trained RL baseline even if it underperforms. DL is an extension if evidence justifies it.

### Phase 8 — Scenarios and robustness
| Batch | Work | Verification |
|---|---|---|
| 8A | Normal, fatigue/skill variation, human absence, robot grasp/reliability loss | Reproducible scenario presets and disturbance traces |
| 8B | Shared-space conflict, disagreement, noisy/delayed observation, time pressure, missing parts | Test each trigger, detection, response and terminal condition |
| 8C | Combined disturbances, unseen configurations, alternative behaviour models | Robustness matrix, bounded termination; isolate final holdout |
Gate: each condition tests a documented research question and has distinct controlled variables, completion/failure criteria and replayable disturbances.

### Phase 9 — Experiment automation, datasets and analytics
| Batch | Work | Verification |
|---|---|---|
| 9A | Frozen recipes, headless runner, matched exogenous streams, parallelism, cancel/checkpoint/resume | Sequential/parallel matching, restart test, no duplicated or lost trials |
| 9B | Versioned decision/task/event/trajectory/metric tables and manifests | Export roundtrip, schema validation, hashes verified, private state trace separated |
| 9C | Paired metrics, confidence intervals, effect sizes, tail risk, sensitivity, ablations, plots | Hand-verified analytic examples; failed trials included; statistical unit explicit |
Gate: reproduce small matched sweep from manifest, resume interrupted batch, verify files. Benchmark runtime and choose sample size from pilot precision, not arbitrary volume.

### Phase 10 — Desktop research workflow
| Batch | Work | Verification |
|---|---|---|
| 10A | Live studio, camera, play/pause/step/reset/speed, overlays, state/task/decision inspector | Real live full run, performance measurement |
| 10B | Validated model/scenario editor, presets, manual disturbances, experiment queue, results | Swap models, vary parameters and run experiment without source edits |
| 10C | Recorded-state replay, timeline seek, bookmarks, comparison, chart and video export if supported | Replay matches recorded state/events; matching comparisons and export tests |
Gate: project creation to run, model switch, experiment, analytics and replay works with real data. Initial ≥30 FPS standard scene target on agreed hardware, headless independent.

### Phase 11 — Validation and release
| Batch | Work | Verification |
|---|---|---|
| 11A | Physics, control, scheduling, policy and observation-leakage validation, timestep study | Validation matrix with reference values, measured outcomes and limitations |
| 11B | Frozen evaluation protocol, paired comparisons, alternative behaviour models, ablations and unseen conditions | Reproducible pilot, effect sizes, intervals, negative results and limitations |
| 11C | Profiling, endurance, error handling, license audit, packaging, clean offline install and guides | Initial 8-hour endurance target; clean Windows install; release manifest |
| 11D | Final regression, source archive, distribution, benchmarks and validation report | Mandatory gates evidenced; outstanding limitations disclosed; user release review |
Gate: finished testable research application. No claim of physical, behavioural or industrial safety validity beyond measured/reference evidence. Any unexecuted hardware tests are explicitly pending.

## 5. Scientific evidence and integrity
- Public data ledger: DOI/URL, license, retrieved version, units, inclusion/exclusion, transformations, SHA-256 and permitted redistribution. Existing v1 four-worker data are a timing proxy; overlapping replay windows are not independent participants.
- Split at worker/session level and chronologically where meaningful; no fitting on held-out workers, scenes or seeds. Freeze evaluation recipes/metrics before final comparisons. Document training/validation/test splits and exclusions.
- Label human variables observed, derived, assumed latent or estimated. Unsupported fatigue, trust and preference models remain synthetic; assess ranges and alternative dynamics. Public timing data cannot validate subjective fatigue or leadership on their own.
- Reconcile robot assets with reference dimensions, joint limits and controls. Check mass/friction/gravity, contacts, motion, timestep sensitivity. Kinematic human dynamics limit biomechanics/contact force interpretation.
- Common random disturbances and keyed streams for matched comparisons; document effects of action-dependent randomness. Define statistical replication unit and report correlation/overlap. No inference of independent human participants from simulated seeds.
- Report makespan, throughput, first-attempt failure, recovery, incomplete episodes, utilisation, separation, unintended contacts, stops, modelled human effort, realised vs predicted cost, authority, decision latency and regret only with valid reference. Include independent safety metrics, not unvalidated injury probabilities.
- Evaluate alternate behaviour models, weight sensitivity, baselines, ablations, generalization and negative results. Report confidence intervals/effect sizes and multiple-comparison corrections where relevant. Define censoring/timeouts and denominators.
- Save versioned configurations, software/dependency and model versions, seeds, data/input/output hashes, platform and tolerances. No guarantee of byte-identical native physics across hardware.
- Public empirical data only for calibration/validation; synthetic experiment evidence is proposed. Confirm institutional acceptance of synthetic evidence before formal thesis use. No new private data collection assumed.

## 6. Release checklist
- [ ] Live closed-loop 3D physical collaborative assembly.
- [ ] Physical manipulation, motion planner, articulated human and simulated safety supervisor.
- [ ] Model registries, config validation and independent replaceability.
- [ ] Explainable allocation, authority, belief, risk and recovery.
- [ ] Baselines, Bayesian estimator, ML predictor and trained RL benchmark.
- [ ] Controlled scenario suite; batch headless experiments and recovery.
- [ ] Schematized datasets, manifests, analytics, replay and exports.
- [ ] Data provenance, validation metrics and documented limitations.
- [ ] Physics, policy, integration, E2E, reproducibility and performance tests.
- [ ] Offline Windows installer/distribution, source and license manifest.
- [ ] User, developer, scientific and plugin manuals; reproducible benchmark examples.
- [ ] User release review and final STATUS.md update.

## 7. Batch process
1. Read PLAN.md, STATUS.md and AGENTS.md. Select next eligible batch with explicit acceptance evidence.
2. Implement coherent vertical slice, preserve previous release, use robust existing libraries where appropriate. No dummy features presented as finished.
3. Run targeted automated tests and relevant integration/live tests. Record exact commands, results and artifacts; classify failures, skipped checks and blockers.
4. Update STATUS.md after every batch with work, changed paths, tests, decisions, open issues, next action and tracker counts. Append history; never overwrite the record of previous work.
5. Continue eligible work requested by user; when technically blocked, document cause and pursue independent batches.
6. Adapt plans with dated rationale and user review for major scope/fidelity commitments. Routine technical choices can proceed autonomously. Research results may falsify the proposed method.

Verification counts are counts of evidenced batches, not effort percentages. Final release requires verified mandatory gates or transparent pending items, with no misrepresentation.







### 2026-12-21 scope clarification (research-first completion)
User explicitly deferred the installation kit. Preserve the existing private prototype; no installer rebuild or independent target installation in this batch. Prior proposal was to replace mandatory 8-hour laptop runtime with accelerated stress and a shorter desktop stability probe; report actual duration and do not mark V04 eight-hour soak passed or imply equivalence. Complete the current source-based research validation, regression, critical decision audit, provenance and usage documentation; keep V05 and final standalone distribution deferred. User release review remains pending. The Phase 11B small matched engineering pilot is not a statistically powered thesis result. The final application must remain locally runnable from the existing environment.
