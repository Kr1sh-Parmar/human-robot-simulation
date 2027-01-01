# Phase 4B human behaviour and timing calibration

Status: implemented, tested on Python 3.12.5. Physical human motion, verification of task completion and the observation/prediction layer are separate components. Nothing in this module grants physical task completion.

## Public source and transformation

Lago Alvarez, Angela (2025), *Dataset of Workers Operation Durations in Assembly Tasks*, Zenodo record 15340717, https://doi.org/10.5281/zenodo.15340717. CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Local raw archive and acquisition hashes: data/public/lago_alvarez_2025/manifest.json (see docs/provenance.md for complete acquisition notes).

Read collaborative files CW1 through CW4 using semicolon-delimited CSV and parse dot-separated hours.minutes.seconds. Each record has worker ID, source CSV line, unit ID, start and end. The derived feature is **R1 start minus Grab in seconds**. This includes possible waiting in a real hood testing/labelling station and is not pure robot or human manipulation time. It is not an empirically measured simulator task duration. Manual-station files MW1 through MW4 remain unmodified and are not mixed into this fit.

Preserve original order. A decreasing Grab timestamp or non-increasing unit number creates a new inferred session, and invalid parsed rows break continuity. These are conservative inferred segments, not independently validated recording session labels. Exclude nonpositive intervals; no other duration outlier removal. Report excluded source coordinates and signed differences. Actual positive rows:

| Worker | Positive rows | Inferred sessions |
|---|---:|---:|
| CW1 | 195 | 4 |
| CW2 | 286 | 6 |
| CW3 | 240 | 5 |
| CW4 | 182 | 4 |
| Total | 903 | 19 |

Exactly three negatives excluded: CW1 CSV line 170 (-52 s); CW4 lines 114 (-4 s) and 147 (-2 s). No zero values. Verify source file SHA-256 against provenance manifest. The JSON result includes the exact four file hashes and all exclusions.

## Causal calibration

Model version 1 fits log durations from an explicit set of at least two training workers. Let y_ij = log(interval_ij), with latent worker log mean theta_i and within-worker residual.

- y_ij | theta_i is Normal(theta_i, sigma^2).
- theta_i is Normal(mu, tau^2).
- mu is the mean of training worker log means. sigma^2 is the equally weighted mean of unbiased training worker within-group variances (minimum 1e-6).
- tau^2 is the sample variance of training worker means minus the mean estimated sampling variance of those means, truncated at zero.

For a held-out worker, use the training prior unchanged. With n completed intervals, posterior log-mean variance is 1/(1/tau^2 + n/sigma^2) and mean is the corresponding precision-weighted average of the prior mean and observed log durations. When tau^2=0 the prior log mean is fixed. Predictive variance also includes sigma^2. Report lognormal predictive mean, median, SD and nominal central 90% interval. Model serialization includes training IDs, training counts, fitted moments and training raw-duration mean, median and SD. The timing model is a statistical approximation, not proof of a causal relation between worker attributes and performance.

Evaluation is leave-one-worker-out (three distinct training workers, one held out). Never use held-out outcomes to fit hyperparameters. Prediction for each held-out row can use only earlier source rows from the same inferred session whose R1 start timestamp is at or before the current Grab start. Exclude overlapping, later and other-session rows. No cross-worker history. Four folds, no random splitting of correlated rows. Baseline predicts the pooled training-worker mean with training SD and a nominal normal central interval clipped at zero. Also report median-point MAE and a cold lognormal model. Metrics aggregate per held-out worker before averaging folds.

Actual evaluation:

| Held-out worker | Baseline mean-point MAE (s) | Causal mean-point MAE (s) | Causal RMSE (s) | Causal 90% coverage | Mean interval width (s) |
|---|---:|---:|---:|---:|---:|
| CW1 | 2.122 | 1.772 | 2.338 | 0.928 | 7.450 |
| CW2 | 1.646 | 1.281 | 1.656 | 0.983 | 7.845 |
| CW3 | 2.428 | 2.445 | 3.586 | 0.817 | 6.940 |
| CW4 | 2.244 | 1.950 | 4.930 | 0.918 | 6.778 |

| Worker-macro average | MAE (s) | RMSE (s) | 90% coverage | Mean interval width (s) |
|---|---:|---:|---:|---:|
| Training mean baseline | 2.110 | 3.256 | 0.946 | 10.471 |
| Cold lognormal | 2.096 | 3.244 | 0.902 | 7.994 |
| Causal lognormal | 1.862 | 3.127 | 0.911 | 7.253 |

The causal model reduces macro error on this feature compared with the baseline but makes CW3 and CW4 RMSE slightly worse. CW3 fold between-worker variance is estimated as zero, eliminating adaptation in that fold. Coverage differs substantially by held-out worker. Four participants, correlated rows, possible waiting, small sample and domain mismatch prevent generalizing to arbitrary human–robot assembly, broad statistical significance claims or estimates of actual human error/fatigue. Do not tune future models on these fold results and claim independent test evidence.

Detailed artifact: validation/results/human_timing_calibration.json (source IDs, hashes, exclusions, each fold fit and metrics, macro averages).

## Replaceable simulator worker models

Both models implement HumanBehaviour and are registered explicitly by register_worker_models(registry). Version 1 model IDs synthetic_worker and empirical_timing_worker. The common methods are initialize, advance, sample_availability and sample_attempt. Private state uses immutable LatentHumanState. Core KeyedRNG streams are domain-separated by worker, task and attempt. Policy draws must use a separate domain.

The empirical alternative differs only in timing. The fitted lognormal duration law is scaled by simulator task nominal duration / training proxy median and synthetic workload, skill and fatigue factors. The fitted between-worker effect is a private reproducible draw keyed by worker and run seed, shared across that worker's tasks; residuals are independent by task and attempt. Prior marginal means/SDs are reported in private attempt objects. This design applies relative variability, not the public station's absolute operation durations to the new simulator. The synthetic model uses an adjustable CV lognormal with its nominal mean after state scaling. No future sampled duration/error, latent worker skill, workload or fatigue should enter policy observations.

Availability is set by an explicit scenario/environment event through advance(available=...). Optional sample_availability supplies one independently keyed experiment-level absence draw per explicit opportunity; do not use a per-tick Bernoulli draw, which makes duration/timestep dependence artificial. Reject positive work or attempt sampling while unavailable. An error draw models behavioral failure susceptibility; physical postconditions are verified independently by the executor.

All following parameters are synthetic, configurable and versioned. Units and permitted ranges are enforced:

| Parameter | Default | Range / units |
|---|---:|---|
| Initial fatigue F | 0.10 | [0,1] dimensionless |
| Initial workload W | 0.00 | [0,1] dimensionless |
| Initial skill S | 0.80 | [0,1] dimensionless |
| Initial available | true | bool |
| Fatigue accumulation rate | 0.0015 | [0,1] per s |
| Max recovery rate | 0.003 | [0,1] per s |
| Learning rate | 0.08 | [0,1] per declared practice credit |
| Fatigue duration gain | 0.60 | [0,10] dimensionless |
| Workload duration gain | 0.35 | [0,10] dimensionless |
| Novice duration gain | 0.80 | [0,10] dimensionless |
| Synthetic duration CV | 0.18 | [0,2] dimensionless |
| Base error probability | 0.01 | [0,1] |
| Fatigue error gain | 0.12 | [0,1] |
| Workload error gain | 0.08 | [0,1] |
| Novice error gain | 0.10 | [0,1] |
| Absence probability | 0.00 | [0,1] per opportunity |

Let u in [0,1] represent the fraction of time doing work and W the declared workload in [0,1]. Fatigue follows dF/dt = a(1-F) - bF, where a = u * accumulation_rate * (1+W) and b = (1-u) * recovery_rate. Use exact constant-demand exponential integration, so dividing a constant work interval into smaller timesteps gives the same state apart from rounding. Skill increases by (1-S) * learning_rate * declared practice credit. No claim of physiological learning-rate accuracy. Time multiplier = 1 + fatigue_gain * F + workload_gain * W + novice_gain * (1-S). Error probability is min(1, base_error + fatigue_error_gain * F + workload_error_gain * W + novice_error_gain * (1-S)). Neither fatigue nor workload nor error susceptibility was estimated from the timestamp data. Use sensitivity analysis, label outputs synthetic, and do not translate latent scales into clinical, occupational or robot safety conclusions.

## Reproduce

From hrc-lab-studio:

    .\.venv\Scripts\python.exe -m pytest -q tests/test_human_behaviour.py

Actual result: 10 passed in 0.63 s, no skips. Tests verify data checksums against upstream manifest, counts and exclusions, held-out mutation invariance, within-session visibility and overlap rejection, all fold metrics, serialization, fatigue timestep invariance and bounds, availability and error extremes, deterministic keyed replay, persistent empirical worker effect and model-registry swap.

Regenerate JSON:

    .\.venv\Scripts\python.exe -c "import json; from pathlib import Path; from hrc_studio.human.calibration import load_timing_rows, evaluate_leave_one_worker_out; Path('validation/results/human_timing_calibration.json').write_text(json.dumps(evaluate_leave_one_worker_out(load_timing_rows()),indent=2,sort_keys=True)+'\n',encoding='utf-8')"

Calibration pipeline and synthetic worker interfaces complete for Phase 4B. Full integration with physical task controllers, observation latency/noise and held-out policy comparisons remains subsequent work. No calibrated human performance, leadership or injury prediction is claimed.
