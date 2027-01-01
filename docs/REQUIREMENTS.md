# Phase 0A — Requirements and reference audit

**Status:** Baseline audit completed 2026-12-18. Implementation and validation of Studio requirements are tracked separately in STATUS.md. This document traces the agreed research scope to the planned implementation phases and acceptance evidence. The existing HRC Lab 1.0 project remains unchanged.

## Research objective and experimental design

Investigate whether uncertainty-aware, risk-sensitive rational choices about task execution and decision authority improve collaboration in a controlled industrial assembly task. Leadership identifies who proposes or has authority over the assignment. Executor identifies who physically carries out an accepted action. Treat these as separate experimental factors. The primary question is not whether a particular policy always wins, but where it performs better or worse, with uncertainty and limitations reported.

Design the simulator as a controlled physical laboratory. A one-human, one-robot workcell supports a repeatable assembly graph, shared zones, configurable disturbances, replaceable models and recorded observations. Contact and verified physical outcomes affect later decisions. Fixed allocation, fastest feasible, expected utility, Bayesian/risk-aware and adaptive/learning policies compare the same physical task, observation boundary and constraints. Include incomplete runs and recovery costs. Use matched random streams for identical external disturbances and record cases where action-dependent outcomes diverge.

## Traceable functional and quality requirements

These requirements describe intended v2 functionality. Evidence entries are expected tests or artifacts, not claims of existing implementation. IDs remain stable as models change. Numerical thresholds from PLAN.md are provisional until Phase 0C freezes the reference scenario and tolerances.

| ID | Requirement | Batch owner | Acceptance evidence |
|---|---|---|---|
| F01 | Single authoritative physical kernel with fixed simulation clock and isolated random streams | 1B, 2B | Repeat same seed/state/tick trace in rendered/headless mode; no future draws exposed |
| F02 | Real 3D industrial assembly cell with actual gravity, contact, friction, inertia and movable bodies | 2A–2B | Reference dimensions, analytical physics and convergence reports |
| F03 | Interactive scene camera, state/geometry inspection and headless execution | 2C, 10A | Live view and headless/rendered parity |
| F04 | Licensed articulated robot/gripper with joint/actuator constraints and transform conventions | 3A | Asset manifest, reference FK checks, joint limit boundaries and unreachable tests |
| F05 | Collision-aware trajectory generation, execution, cancellation and replanning | 3B, 5C | Clearance and trajectory tracking tests; moving obstacle stop/replan |
| F06 | Physical grasp, lift, place/release with pose and settling verification; failed grasp and bounded recovery | 3C, 5B | Nominal repeat trials, classified misplacement/slip/drop case, no object teleportation |
| F07 | Kinematic articulated human with constrained reach, collision geometry and object interaction | 4A | Reach/joint boundary, physical interaction and motion trace checks |
| F08 | Replaceable human timing, skill, availability, error and fatigue/workload assumptions | 4B | Parameter source ledger and model-swapping demonstration |
| F09 | Separate latent truth, allowed observations, beliefs, forecasts and uncertainty | 1B, 4C | Hidden-state isolation and causal held-out forecasts; noise/delay/missingness checks |
| F10 | Assembly task DAG, resource ownership, eligibility, physical completion predicates and terminal failure | 5A–5B | Precedence/mutex/postcondition invariants, nominal completion, injected failure |
| F11 | Concurrent collaboration and bounded protective stop, release, recovery and deadlock handling | 5B–5C | Interrupted worker, shared zone, blocked path and unsolvable case tests |
| F12 | Feasible-action baselines compared under identical constraint and observation contracts | 6A | Exhaustive small problems and known forced constraints |
| F13 | Expected loss, Bayesian estimation and CVaR with explicit units, horizon, weights and deterministic ties | 6B | Hand-calculated objective/tail cases and observed prediction updates |
| F14 | Independent allocation and authority policies; disagreement, switching cost, hysteresis and explanations | 6C | Controlled leader/executor combinations, observed handover/no-handover cases |
| F15 | Empirically grounded learned predictor with grouped/temporal holdout; reloadable trained artifacts | 7A–7B | Provenance, split manifest, baseline comparison, reload parity and no training/test leakage |
| F16 | Gymnasium interface and trained PPO benchmark using same observation and safety contracts | 7C | Training and evaluation seeds, model checkpoint, independent test runs, invalid action handling |
| F17 | Controlled scenarios with disturbances and alternate human-model configurations | 8A–8C | Replayable disturbance schedule; predeclared robustness and held-out test set |
| F18 | Batch/headless experiments with matched exogenous inputs, parallelism and resume | 9A | Sequential versus parallel and resumed trace comparisons; no duplicates or omitted failures |
| F19 | Versioned trace and dataset schemas, explicit units, manifests and input/output hashes | 9B | Export/reload/schema tests; private truth documented separately from policy observations |
| F20 | Analysis with paired outcomes, uncertainty, effect sizes, tail metrics and sensitivity, including failed trials | 9C | Independently computed small examples and explicit statistical unit |
| F21 | Desktop project editor, model/parameter configuration, scenarios, event/decision inspector, controls and replay | 10A–10C | End-to-end interactive run, changing a model without kernel edit, saved trace replay agreement |
| Q01 | Typed interfaces, configurable model registry, dependency versions, seed control, data-only configurations | 1A–1B, 7B, 10B | Invalid config rejection, seed isolation, registered model plug-in swaps and reconstruction from manifest |
| Q02 | Physical and temporal correctness independent of policy objective | 2B, 3B, 5A–5C, 11A | Physics, postcondition, feasibility and collision tests; no bypass by learned policy |
| Q03 | Public empirical calibration provenance and explicit synthetic assumptions | 0C, 4B–4C, 7A, 11B | Source/transform/license ledger, grouped holdout, no claim of human population effect from synthetic runs |
| Q04 | Offline Windows distribution and performance, documentation and recovery | 11C–11D | Clean install, endurance benchmark, release/source manifests and recorded limitations |
| Q05 | Preserve v1 reference independently and permit reproducible comparison to analytical baseline | 0A, 6A, 9C, 11B | Frozen manifest hashes, independent smoke/regression tests and documented mapping limits |

## Measurement requirements

Record run termination, completion fraction, makespan (only with clear censoring rules), throughput, first-attempt errors, retry/recovery time, idle/busy utilization, physical contact and minimum separation, simulated stops, decision costs/predictions, candidate alternatives/rejection reasons, policy/authority/constraint choice, leader transfer count and latency. Save latent simulated workload/fatigue as model outputs labelled synthetic. Do not transform latent fatigue into physical injury or medical/psychological measurements. For comparisons, preserve failures and timestamps; use paired outcomes with explicit replication unit and denominators. Include risk and productivity trade-offs and counterexamples.

## Literature alignment

The local reviewed-literature package at C:\HRC\output\research includes the ranking/analysis PDF and paper PDFs. This audit uses the prior source review documented in v1 DESIGN.md and the locally verified filenames; it does not claim fresh replication of each paper or a systematic novelty search.

| Local paper / predecessor reference | Research design implication |
|---|---|
| 07_Petzoldt_2022_Dynamic_Allocation_Assembly.pdf | Assembly allocation and controlled interruption; process-time reference, with limited aggregate calibration |
| 04_Liu_2022_Stochastic_Task_Proficiencies.pdf | Online performance estimation from preceding observations, stochastic task proficiency and held-out predictive evaluation |
| 03_Ali_2022_Artificial_Trust.pdf | Explicit estimated capabilities and expected payoff; treatment of artificial trust requires distinct assumptions |
| 12_Faroni_2023_Task_and_Motion_Planning.pdf | Task/trajectory feasibility feedback and dynamic interruption, separate motion and task layers |
| 17_NoormohammadiAsl_2022_Leader_or_Follower.pdf, 15_Gombolay_2015_Decision_Making_Authority.pdf, 16_Karakikes_Nathanael_2023_Decision_Authority.pdf | Distinguish leadership, proposal/authority and assignment, evaluate fixed and adaptive modes |
| 05_Nikolaidis_2017_Mutual_Adaptation.pdf, 14_Nikolaidis_2017_Shared_Autonomy.pdf | Treat collaborators' responses, uncertainty and authority as behavioral model assumptions |
| 20_Orlov_Savko_2024_RW4T.pdf | Example of recording human/robot behaviour in a simulated setting; disaster-response data cannot be directly treated as assembly behaviour |

The specific novel algorithm remains open. Prior literature and dataset feasibility make the direction plausible but do not establish novelty or journal acceptance.

## Empirical versus synthetic data

- **Public empirical timing:** v1 intervals.csv derives from Angela Lago Alvarez (2025), *Dataset of Workers Operation Durations in Assembly Tasks*, DOI 10.5281/zenodo.15340717, attributed CC BY 4.0 in the v1 documentation. Raw source retrieval, license and transformation replication are Phase 0C provenance work. The variable is integer seconds from Grab to R1 start. It may include waiting or coordination delay and is only a tempo proxy. Local rows: CW1 196 (195 positive), CW2 286 (286 positive), CW3 240 (240 positive), CW4 184 (182 positive). Positive interval means by worker: 6.836, 6.521, 8.613, 6.780 s respectively. Three exclusions are the nonpositive values. Training on CW1–CW3 yields 721 positive observations; CW4 has 182. The four workers limit generalization.
- **Aggregate reference:** Petzoldt et al. (2022), DOI 10.3390/app122412645, Table 4 static balanced means; v1 calibrates a common scale to 153.0 s for one unit/no delay, with seven aggregate checks from the same article. These are process-level values and cannot identify individual human/robot times, fatigue or failure probabilities. v2 use as optional aggregate comparison only after the task definitions are aligned.
- **Synthetic simulation assumptions:** v1 per-step durations and error probabilities, variation, human/robot speed fractions, delay schedule, authority bias, switching threshold, rework duration, generic arm geometry and obstacles are synthetic. v1 replay windows from a worker are correlated. Geometry, psychological constructs and synthetic disruptions require separate sensitivity studies or data support.
- **Future Studio data:** new physical manipulations generate simulated state observations and outcomes; they are not new human-subject observations. Human fatigue, workload, skill progression, trust and decision preferences remain hypothetical model processes unless a suitable public empirical dataset establishes that measurement. Keep calibration and test data separate and freeze splits before model selection.
- Public empirical calibration plus simulated experiments is the planned thesis strategy; confirm that institutional public-data-only rules permit synthetic experimental evidence before formal thesis claims. Development can proceed independently.

The empirical data are referenced here to define requirements and limits. The Phase 0C provenance ledger should separately verify redistribution rights, raw source hashes, and any transformations; retain exclusions and uncertainty about data suitability.

## Verification of v1 reference (2026-12-18)

- Inspected README.md, DESIGN.md, engine.py, motion.py, collision.py, experiment_suite.py, worker_model.py, calibration.py, intervals.csv, and v1.0.0 manifest.
- Ran from C:\HRC\hrc-lab: `python -B -m unittest discover -v`. All 56 tests passed in 3.722 seconds, including Python/browser parity, static geometry, causal forecasting, risk calculations, fixture exclusivity, authority and rework, batch artifacts. This verifies only the existing analytical baseline.
- Independently computed SHA-256 of all six input files listed in benchmarks/v1.0.0/manifest.json and both output files. All eight hashes match the manifest. The archived comparison contains 24 scenarios and 4,320 rows, 24 × 6 policies × 30 seeds. No new benchmark outcomes were generated for this audit.
- Computed positive-value counts and means from the local timing CSV; file SHA-256 matches the archived input fingerprint F91F41583A188007A33124D2BB24BE4E870371508D38F5476ECF5313F48031D0.
- No v1 source changes or web builds made. Tests use -B to avoid new bytecode files.
