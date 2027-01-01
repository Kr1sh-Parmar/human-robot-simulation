# Phase 0A — v1.0 reuse inventory

**Reference:** C:\HRC\hrc-lab, VERSION = 1.0.0. **Preservation:** treat this as a reference implementation independent of Studio. Reuse algorithmic concepts and test examples where relevant. Do not import the complete event scheduler as the new physical kernel, copy browser visualization code into the desktop engine, or infer physical validity from a passing v1 regression.

| Reference item | Existing behavior and evidence | Proposed v2 reuse / replacement |
|---|---|---|
| engine.py / Scenario, Step, STEPS, ZONE_MASKS | Frozen validated configuration and eight operation DAG per unit; six units maximum; base/cover exclusive resources. Synthetic durations and Bernoulli error probabilities | Keep immutable configuration, typed task definitions and resource invariants; rewrite task predicates/graph as physical assembly operations. Do not retain arbitrary durations as measured values. Phase 1A/5A |
| engine.py / draw(seed, unit, step, channel) | Stable 32-bit keyed random draws shared with JavaScript; pairs risk/assignment comparisons using the same seed | Design domain-separated seed streams keyed by scenario/task/attempt/variable. Retain reference tests for order independence and no future shocks. Phase 1B |
| engine.py / simulate | Discrete event scheduling, advancing to next completion/dispatch/interruption; only one task per agent; observed failures and delay events update forecasts | Isolate useful scheduling logic from timing engine; replace event advancement with fixed physics/control clock and task state machines. Physical postcondition is prerequisite for done, including recovery. Phase 1B/5 |
| engine.py / _options, estimate, score_pair | Computes capability-filtered candidates, wait + duration, expected error penalties, earliest finish and greedy local two-ready-task lookahead | Port comparable baseline objectives; replace travel estimate and feasibility with observed path/availability state; log every candidate/rejection and wait. Phase 6A |
| engine.py / duration_support, distribution_risk, risk_cost, score_risk | Weighted finite duration support, Bernoulli penalty, fractional upper CVaR mass and expected/tail blend; two tasks serialized on same agent or fixture | Use weighted CVaR numerical examples as independent test fixtures; implement stricter validation, arbitrary scenario/support/alpha; explicitly account for physical execution uncertainty, correlation where applicable and consistent units. Phase 6B |
| engine.py / _authority_choice | Two proposal sources: policy and biased operator; absent operator delegates to policy; adaptive hysteresis threshold, forced constraint when one choice | Separate authority plug-in from allocation and feasibility; document incumbent, proposals, transfer cost, switching threshold/reason; allow human proposal to disagree while physical supervisor constrains both. Phase 6C |
| engine.py / repair logic | After observed initial fault, fixed repair time and repeat route; retains fixture/agent lock; errors still penalized | Port timing/locking/nonanticipation invariants. Replace forced-success timer repair with physical recovery states, attempt limits, verified postcondition and explicit incomplete result. Phase 5B |
| motion.py | Synthetic 2-link planar arm (420 mm/360 mm), single elbow branch, joint/angular-speed checks, waypoint times | Keep only geometry/limit test pattern and clear failure reason. Licensed articulated arm, meters/radians, 3D FK/IK and time-parameterized trajectory controller will replace this in Phase 3 |
| collision.py | Static circular obstacles and capsule clearance; bounds a continuous planar joint sweep, detour if direct blocked | Use conservative sweep idea and endpoint-only check counterexample as regression inspiration. New full robot/body/held-object geometry and dynamic contacts/obstacles, planner and protective supervisor. No claim 2D clearance proves 3D safety. Phase 3B/5C |
| worker_model.py / fit, engine.py / worker_prediction | Four-worker filtered proxy, random intercept log-duration prior and causal posterior from completed observations | Keep a transparent simple predictor as baseline; isolate public-data fitting, explicit seed/split/data manifests and latent behavior interface. Use independent held-out worker metrics; don't validate psychology from tempo. Phase 4B–4C/7A |
| calibration.py | Global aggregate calibration to published static balanced mean; chronological forecast error and coverage | Retain as an optional process-level reference and test data loader. Compare only if Studio task setup/units align. Reimplement grouped evaluation with clear data provenance. Phase 4C/7A |
| experiment_suite.py / analyze, critical95, cost_tail, manifests | Matched policies by seed, duplicate/completeness checks, paired approximate t intervals (suppressed overlapping Worker replay), p95 and fractional tail estimator, atomic output | Port independent statistics fixtures and manifest verification patterns; include incomplete/failed outcomes as explicit records, resume, parallelism, paired metrics and dependence-aware analyses. Phase 9 |
| web/offline.js, motion.js, collision.js and tests | Standalone browser mathematical parity; no physical backend | Independent v1 release remains useful. Do not maintain a second Studio physical kernel or reuse browser 2D animation as 3D. Phase 1/2 |
| web/scene.js, lab.js, experiments.js, test_*_ui.js | Graphical replay, scenario/policy controls, timeline, decision inspector, event journal, comparative output | Use interaction concepts and acceptance flow; build native Qt controls on one kernel's real state/recorded snapshots. Phase 10 |
| build.py, HRC-Lab.html, HRC-Lab-source.zip, server.py | Offline HTML, release archive and optional Python HTTP server | Keep unchanged for v1. Studio has local native distribution with clean install/offline smoke test and dependency/asset licenses. Phase 11C |
| benchmarks/v1.0.0 | 4,320 historical synthetic analytical rows; manifest verified against 8 file hashes, including empirical-derived timing proxy input | Frozen analytical benchmark and baseline behavior checks, not a ground-truth 3D trajectory or physical experiment. Phase 6/9/11 |

## Analytical baseline translation

| v1 policy | Studio candidate |
|---|---|
| Fixed assignment | Predeclared task-type preference, fallback only among feasible alternatives |
| Earliest finish | Available/eligible agent with minimum predicted completion |
| Expected cost | Expected time and error/recovery loss conditioned on allowed observations |
| Pair lookahead | Horizon-limited joint task assignment, same resource constraints |
| Bayesian lookahead | Same lookahead plus adaptive causal duration forecasts |
| Risk-aware lookahead | Expected plus CVaR loss based on uncertainty |
| Policy / Operator / Adaptive authority modes | Robot policy-led / simulated human-led / adaptive authority, independent executor choice |

Do not promise numerical equality after 3D physical tasks, timing, objective and scenario changes. If an explicit legacy compatibility experiment is desired, run the frozen v1 separately under its archived settings and label it analytical. Studio baseline performance is evaluated under its common physical kernel and comparable permitted information.

## Reuse invariant checks

- Forced capability and geometry constraints override preferences and objective scores.
- No two owners of one exclusive resource; all dependencies satisfy verified postconditions; failures do not release successors as completed.
- Completion and failure observed only when they occur; predictions from previous observed history, not future hidden truth.
- Deterministic and independently keyed exogenous random streams; no policy-dependent RNG consumption shifts common disturbances.
- Decision trace distinguishes leader, executor, constraint and rejected alternatives. Transfer counts use documented denominator and treatment of forced choices.
- Risk scores use documented normalization and expected/tail mass. Recheck arbitrary alpha and invalid distribution inputs before plugging into v2.
- Seed, version, config, model/data/asset provenance and artifact hashes attached to experiment.
- Failed and incomplete episodes explicitly retained; no population inference from overlapping worker windows.

Regression verification: 56/56 existing Python tests passed on 2026-12-18. See REQUIREMENTS.md for commands/data audit. This supports the reference reuse strategy only; no new physical capability has been verified in this audit.
