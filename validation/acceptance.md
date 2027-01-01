# Validation and acceptance protocol — HRC Lab Studio 2.0

Version 0.1, 2026-12-18. Design acceptance targets, not results. The primary scenario is docs/scenario-spec.md. Record actual results, environment, commands, logs, plots, hashes, numerical tolerances and failure reasons in validation/results/ or a versioned release manifest. Refer to PLAN.md and STATUS.md for implementation progress. This protocol validates software and stated simulation approximations; it cannot establish real-world worker psychology, injury risk, or robot safety certification.

## 1. Verification rules

For every planned test, record ID, requirements/batch mapping, input fixture and seed, oracle/reference equation/source, metric, predeclared threshold, measured value, outcome (pass, fail, partial, blocked, or not run), environment and artifact path. Pass requires a measured result. A failed target leads to diagnosis and correction or a justified, documented target revision made before held-out policy evaluation. No skipped tests, placeholder output or screenshots alone qualify as measured physical validation.

Initial acceptance values below are frozen engineering **design targets** unless actual asset/engine feasibility requires a reasoned update. Phase 0 runtime, asset tests and geometry review determine final feasible tolerances. Do not silently revise thresholds from observed comparative policy outcomes. Repeated computation must use identical input artifacts/versions and deterministic streams. Cross-machine bitwise identity is not promised; compare exact discrete events and separately declared floating-point tolerances.

## 2. Physics and robotics verification

| ID | Batch | Test fixture and reference | Initial acceptance / evidence |
|---|---|---|---|
| P01 | 2A | Scene load, metre-scale dimensions, positive masses, finite/physical inertia, nonintersecting static geometry | all schema and geometry checks pass; document any intended support/guide contact |
| P02 | 2B | Isolated 0.1 kg sphere released at z=1 m, zero initial speed, g=9.81; sample before contact at t=0.25 s against z(t)=z0-gt²/2 and v(t)=-gt | displacement and speed relative error <=2%; report timestep and solver |
| P03 | 2B | 0.1 kg block on level plane, known kinetic friction target mu=0.30, initial speed 1 m/s; compare deceleration to mu*g and pre-stop velocity, excluding acceleration/start transient | fitted deceleration within 5% of reference if solver/contact friction convention matches; otherwise record validated engine-specific equivalent and discrepancy |
| P04 | 2B | Box settling on plane, gravity, passive support; track last 0.5 s in 5 s run | finite state; mean vertical pose within 2 mm of support; speed <=0.02 m/s/angular <=0.1 rad/s, no persistent unphysical penetration >2 mm |
| P05 | 2B | Same free fall/settling/slide at dt=0.002, 0.001 and 0.0005 s | convergence reported; finest results satisfy independent reference tolerances; production dt accepted only if it also passes |
| P06 | 2B/3C | Object contact with obstacle, support reaction and removal; intentionally failed grip | detects collision/drop and correct failure state; no teleport, NaN or unbounded energy |
| P07 | 2C/1C | Identical physics inputs with headless/offscreen/live rendering; 1,000 fixed ticks | same tick count, events and discrete state; same-machine state differences initially <=1e-9 m or rad for doubles, measured tolerance justified if necessary |
| R01 | 3A | Imported arm link/joint coordinate conventions, joint limits and FK against official geometry and independent reference transforms | each joint name, direction and limits match official source or documented conservative restriction; pose error <=1 mm/0.5 deg over 20 non-singular configurations |
| R02 | 3B | Pregrasp/grasp/lift/transit/place/release/retreat goals for every flexible task; unreachable, colliding and out-of-limit targets | valid path with FK position <=5 mm, orientation <=3 deg at key pose; unreachable targets rejected with reason; no invalid path marked feasible |
| R03 | 3B | Execute joints along a known trajectory with feedback, endpoint and stepwise limit checks | RMS tracking error <=0.02 rad, max endpoint <=0.01 rad; no joint limit violations beyond 1e-5 rad numerical tolerance; log speeds and planned/executed paths |
| R04 | 3B | Known collision obstacle in direct path, reachable detour, completely blocked variants | planner returns valid detour or explicit infeasible outcome; actual contacts agree with geometry evaluator and no false-success route |
| R05 | 3C | Fixed suite 100 nominal pick/place trials across approved starts, target poses and allowed symmetry | >=95 success/100; each accepted success satisfies physical predicate (<=10 mm/5 deg pose, stable 0.5 s); list all failures and attempt count |
| R06 | 3C | Open-gripper/no contact, disturbed placement, slipped component, obstructed release, unreachable goal | all injected failure cases detected; success flag never emitted merely on timer; safe stop and bounded recovery |
| H01 | 4A | Human motion goals, upper/lower reach boundary, joint posture and stance constraints | physically valid reach for all H-eligible nominal goals; unreachable returns explicit refusal; kinematic motion remains bounded |
| H02 | 4A | Human reaches, manipulates object, releases at target, object remains on support | no teleport during approach or transport; any ideal attachment disclosed and recorded; same postcondition check as robot |
| H03 | 4A/5C | Crossing human/robot collision proxies, protected workspace request, permitted staged handover | proximity stop/slow triggers at declared thresholds (0.10/0.20 m initial); no unintended agent-agent contact in nominal/avoidable scenario; distinguish explicit injected contact tests |

R05 is a simulator reliability acceptance suite; 95/100 does not mean 95% real-world robot reliability. R01 reference from robot provenance may be an independent transform chain from official joint origins or trusted URDF/FK. A comparison of the same function to itself is not independent. P03 friction equation is valid for sliding without rotation under a Coulomb model; choose fixture and contact settings accordingly. P04/P05 target values are selected to keep contact/settling errors below 10 mm task tolerance and expose integration artifacts; they are not model-specific measured accuracy yet. Nominal speeds and separation are simulated test limits, not certified industrial thresholds.

## 3. Kernel, task and decision verification

| ID | Batch | Test | Acceptance |
|---|---|---|---|
| K01 | 1A | clean environment from lock, package import, CLI help, sample config | deterministic smoke result, invalid schema rejected with reason |
| K02 | 1B | clock tick monotonicity, pause/single-step, keyed RNG repeat/reorder, serialization | no lost/doubled ticks, same keyed values independent of call ordering, same snapshot after reload |
| K03 | 1B/4C/6A | restricted immutable observation/belief inputs; change hidden states/future draws with identical allowed information | policy choice and candidate scores unchanged with fixed policy seed, unless permitted observed history differs |
| T01 | 5A | DAG cycle, missing node, dependency and capability tests; duplicate reservation | rejected invalid graphs; no dispatch before predecessors; locks atomic, no simultaneous conflicting ownership |
| T02 | 5B | Full nominal assembly: A1–A8, independent A1/A2 or base/cover operations, both agents execute at least one task | verified final assembly and state trace; independent work can overlap when physically safe; no premature complete |
| T03 | 5C | Inject obstacle, actor interruption, failed grasp and unresolvable scene | stop/replan/reassign or explicit infeasible termination <= configured episode limit; release locks only safely |
| T04 | 5C | Resource deadlock or repeated failure | no infinite loop; bound attempt count, trace reason, retain incomplete trial |
| D01 | 6A | hand-calculated feasible actions, fixed and greedy policies; capability mask and illegal proposal | exact discrete actions/rejection and reason; no disallowed dispatch under any policy |
| D02 | 6B | analytic mean, variance, posterior update, weighted expected utility and CVaR with fractional tail mass | absolute normalized scalar error <=1e-9 against independent small enumerator; deterministic tie-breaking |
| D03 | 6C | four leader/executor combinations, controlled transfer benefit below/above threshold, leader absent, agreement/disagreement | expected choices, switching logic and hysteresis; leader distinct from executor; log candidates and costs |
| D04 | 6C | identical pre-failure observations in pair of runs, inject observed physical manipulation failure in one only | policy history matches up to observation change; thereafter responds according to explicit risk/recovery rule |
| D05 | 6A–C | adversarial policy proposes forbidden/out-of-range action, hidden state request, excessive switching | safety/feasibility rejects before dispatch; physical runtime and task graph enforce invariants independently |

For T02, design fixture concurrency so A1/A2 or A3/A5 may overlap after validated physical clearance. If one overlap is infeasible, preserve declared workspace conflict and prove a different independent pair; never bypass clearance simply to demonstrate concurrency. K03 tests lack of privileged data via explicit contract, not only performance differences. Decision records store allowed snapshot, alternatives, selection/rejection reasons, predicted mean/tail loss, switch cost and realised outcome link. Regret only where exact reference solution or oracle is explicitly defined.

## 4. Learning, research data and evaluation

| ID | Batch | Test | Acceptance |
|---|---|---|---|
| M01 | 4B/4C/7A | Fit public timing proxy from training workers; chronological/grouped split; provenance and observation availability | record IDs, license, preprocessing, held-out workers and non-overlap tests, prediction errors versus simple baseline; no access to test outcomes at fit time |
| M02 | 4C/7A | Check calibrated predictive distribution where sample permits | report MAE, RMSE, interval coverage and interval width; predeclare model comparison and avoid claiming accuracy beyond dataset |
| M03 | 7B | Save and reload fitted estimator; swap alternative predictors and allocation/authority policies using config registry | same predictions after reload within declared tolerance; two predictors and two policies replaceable without kernel edits |
| M04 | 7C | Gymnasium wrapper, observation schema, action masking or rejection, reward, seeded reset/step/terminal logic; trained PPO independent evaluation | smoke and reproducibility, checkpoint and learning logs; all executed actions feasible, including random/adversarial policy; performance may be worse than baseline |
| S01 | 8A/8B | Every versioned nominal/disturbance condition | reproducible event timing, severity, observed/hidden distinction and terminal reason; injected perturbation changes physical world where appropriate |
| S02 | 8C | frozen unseen worker, layout and combination cases | no tuning on final holdout, no nontermination, compare full result distribution |
| E01 | 9A | pinned recipe on same runtime; same seeds sequential vs parallel, interrupt/checkpoint/resume | duplicate/missing trial IDs zero, key metrics and discrete traces match within declared solver tolerance |
| E02 | 9B | versioned export schema, cross-file keys, input/output hashes, parse/readback | valid data files, all foreign keys resolvable; include failed runs; manifests contain model/scenario/software versions and keyed seeds |
| E03 | 9C | hand-computed small paired-difference and empirical-CVaR samples with ties, incomplete run, empty group | exact reference aggregates/quantiles under documented conventions; terminal categories and denominators visible |
| V01 | 11B | predeclared comparison protocol, matched disturbance seeds, alternate models, ablations, sensitivity | report paired effect sizes/intervals, all outcomes and limitations; no superiority acceptance constraint |

Do not require a positive algorithm result. The public worker timing sample in v1 covers only four workers with duration proxy and overlapping replay observations. Report actual count of observed worker tasks/workers, grouped holdout and the proxy nature. Synthetic simulation runs inform internal robustness, not independent human-subject significance or validation of latent fatigue, trust and authority states. Additional public sources must be provenance-reviewed before use. Data rights, external representativeness, ethics requirements and institutional use of synthetic simulation are separate from application software acceptance.

### 4.1 Minimum comparative investigation

- Pilot using small matched run set with frozen scene and logged nominal/disturbed cases; estimate precision/runtime and inspect failure modes. Choose final replication count using pilot variation of paired differences and target interval width, recording methodology before final evaluation.
- Compare fixed/default, human-first, robot-first, fastest feasible, expected utility, Bayesian risk-aware and adaptive leadership, ML-assisted predictor and RL baseline under same feasibility/observation contracts. Treat omniscient full-information policy only as separately labeled oracle; do not include its hidden inputs in ordinary decision policies.
- Use allocation × leadership factorial comparison to distinguish who leads from who performs. Include no-belief, no-risk, no-switch-cost and fixed-authority ablations with all otherwise matched parameters. Test different assumptions on synthetic human fatigue/workload/preferences and risk/reward weights. Keep evaluation metrics independent from reward/utility.
- Match scene/profile, seeds and exogenous disturbances between policies. Action-dependent events may legitimately differ; key random streams by stable IDs and declare dependence. Hold out worker/session groups, layout and seeds from fitting/training.
- Predeclare primary outcomes (makespan with bounded timeout classification; first-attempt success/terminal completion; unintended agent-agent contact and separation) and tradeoffs. Secondary metrics include idle/active time, energy surrogate only if measured, modelled effort, stop/replan/retry counts, authority changes, uncertainty calibration, response time, objective decomposition. No inference of injury probability or measured psychological fatigue from simulation.
- Report paired differences with intervals/effect sizes at proper replication level. Hierarchical/grouped resampling where worker-level inference is supportable; otherwise report simulated variation explicitly. Handle timeouts and unfinished work with transparent terminal categories and sensitivity; do not drop failures or replace them with arbitrary makespans. Multiple comparisons correction where relevant. Evaluate tail outcomes with stated quantile method.
- Record all runs, including unfavorable results and failed setups whose failure cause may indicate simulator defects. Separate software failures from scenario failures and publish exclusion rules before final comparisons.

### 4.2 Metric definitions for first release

| Metric | Unit / calculation |
|---|---|
| Makespan | simulation seconds from first dispatch opportunity to verified assembly terminal success; timeout/incomplete separate, record elapsed time for all |
| Completion and first-attempt success | proportion of episodes completed; task success before retry divided by attempted tasks; record missing/not-started distinctly |
| Utilization | total active work/transit/handling duration / episode time per agent; paused and stopped time labeled separately |
| Recovery | failed attempts, protective stops, retries, reassignments; duration from observed failure to verified resolution or terminal failure |
| Minimum separation | min signed distance between designated human and robot proxies over observed ticks; report discretization limitations; exclude only declared permitted contacts |
| Unintended contact | episodes and duration for designated nonpermitted geom pairs, aggregated by contiguous contact intervals; threshold documented |
| Leadership | authority switches per episode, time/decision fraction per leader, pending/unavailable proposals, disagreement |
| Modelled effort | integral or accumulation of declared fatigue/workload variable; dimensionless synthetic measure with separate uncertainty; not physiological outcome |
| Predictive calibration | duration MAE/RMSE, predicted interval coverage and width, probabilistic failure Brier score if labels support such a model |
| Decision latency/quality | measured wall time for decision, simulated response delay separately; predicted/realized independent costs; decision regret only vs named valid reference |

## 5. Desktop and release acceptance

| ID | Batch | Test | Acceptance |
|---|---|---|---|
| U01 | 10A | Real live scene, camera, state/event/decision inspector, pause, step and reset | no mock data; simulation events consistent with visible state, correct pause/reset/step |
| U02 | 10B | Edit named settings and swap policy/model; save/open project, inject disturbance, enqueue runs, view result | valid config roundtrip, invalid config error, no source edits required |
| U03 | 10C | Replay seek and compare matched scenarios | recorded physical poses/events match; replay does not recompute divergent stochastic path; no invented trace |
| U04 | 10A/11C | Agreed reference workstation, nominal live scene over 60 s, record resolution/camera/graphics settings | initial median >=30 rendered FPS target, p95 frame time recorded; measure simulation real-time factor and separate headless throughput; if hardware unavailable mark pending |
| V02 | 11A | Run complete reference tests including physical, controller, model and observation isolation | acceptance matrix contains measured results and failure explanations; mandatory invariants pass |
| V03 | 11C | Automated regression and critical decision coverage | all mandatory regression tests pass; initial target >=90% branch coverage for critical decision logic, measured and gaps listed |
| V04 | 11C | Continuous mixed headless/desktop workload for 8 h, checkpoint and recovery | no application crash, nonfinite state or data corruption, record CPU/memory and completed/failed tasks; environment and workload documented |
| V05 | 11C | Install packaged distribution on clean supported Windows target without internet; run demo and headless test, export data | app and CLI run offline with licensed included assets; installation and recovery docs validated |
| V06 | 11D | Release artifact integrity and independent reproducibility | source, package, dependency/asset licenses, checksums, example config, test evidence, user/developer/scientific/plugin guides; user review outstanding until performed |

Release readiness requires individual verified acceptance gates. A simulator may be useful despite explicitly pending human validation or target-hardware trials, but release claims must describe these limitations accurately.
