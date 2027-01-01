# Model card: causal timing-history ridge regression (phase 7A)

**Version:** `ridge_timing_history@1`, feature schema `causal_history_log_v1`, data-only artifact schema 1. Developed and evaluated 2026-12-21. This is a deliberately small supervised ML model; it is not a neural network, learned robot controller, or trained allocation policy. Native rollout / rational decision integration is a separate 7B gate.

## Intended use, target, and provenance

Estimate a positive *recorded timing proxy* from completed causal intervals: a future `R1 start - Grab` (seconds) in an ongoing collaborative process. The forecast provides point and approximate distribution estimates. It must not be interpreted as calibrated simulator task-time prediction, human fatigue/skill/mental-state recognition, physical task success probability, or industrial safety guidance. Source: Lago Alvarez, Angela (2025), *Dataset of Workers Operation Durations in Assembly Tasks*, Zenodo record 15340717, https://doi.org/10.5281/zenodo.15340717, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Original data and acquisition hashes are in `data/public/lago_alvarez_2025/manifest.json`. The existing `human/calibration.py` parser preserves row IDs, explicitly records exclusions, and infers session boundaries from timestamp/unit reset; intervals can include waiting. Manual-station `MW*.csv` have a different target and are not included.

The adapter `learning/dataset.py` verifies the four local CW CSVs against the acquisition manifest. It uses 903 positive intervals, excluding only three nonpositive intervals already documented in `validation/human_behaviour.md`: CW1 row170 -52 s; CW4 row114 -4 s and row147 -2 s. It retains the 65 s held-out extreme. Source files are not altered.

## Frozen training / evaluation protocol

| Workers | Role | Rows | Inferred sessions |
|---|---|---:|---:|
| CW1-CW3 | development (fit and grouped inner validation) | 721 | 15 |
| CW4 | locked holdout for this new model | 182 | 4 |

CW4 is excluded from fit, preprocessing statistics, alpha selection and residual variance calibration. This matches the project's earlier calibration convention, but prior Bayesian analyses have already evaluated this worker: **not a new independent or pristine confirmatory cohort**. It is a held-out worker for the new fit, with only one evaluation worker and correlated serial observations. Any future model revision guided by this result must treat CW4 as development/evaluation already inspected and seek an independent dataset for strong claims.

Feature vector at target `Grab` uses only strictly earlier CSV rows from the same worker and inferred session, with earlier `R1 start <= current Grab`. Future rows, current target, incomplete/overlapping durations and other sessions/workers are excluded. No absolute timestamps, worker IDs, target fields or hidden simulator values are input features. In source-row order: `has_history`, `log1p_history_count`, `last_log_s`, `recent3_mean_log_s`, `session_mean_log_s`. For empty history impute three log features using training-partition median log duration; a missing-history indicator remains explicit. Standardize using training-partition population means and SDs, with zero-variance feature scale set to 1. Training features and extraction hashes are reproducible. Held-out features are constructed only after fit and baselines freeze; held-out histories may contain **previously completed** CW4 measurements, online adaptation without model refit. Four cold rows vs 178 with prior history.

A NumPy ridge regression estimates log(seconds). Objective: sum of squared log errors plus alpha times squared standardized coefficients; intercept unpenalized. Grouped validation leaves each of CW1/2/3 out in turn, recomputing fill/scaling within that fold. Select alpha minimizing mean of worker-validation log MSE, ties lower alpha. Candidate grid fixed before reading CW4 metrics: [0.01, 0.1, 1, 10, 100]. Selected alpha 1, grouped log MSE 0.08316708 (near ties among 0.01-10). Use selected model's out-of-fold development-group MSE as approximate predictive log variance (minimum 1e-6); no interval guarantee. Report lognormal mean, median, SD and central nominal 90% interval. Report probability of proxy duration >10 s and Brier error; this threshold is a timing event, **not a failure label**. Proper error labels are unavailable in these records.

## Measured CW4 held-out evaluation

The baseline models are train-only pooled lognormal and the existing Bayesian causal prior updater, with the same accessible history and the same excluded rows. No claim of superiority over Bayesian prediction.

| Model | Mean-point MAE s | Median-point MAE s | Mean-point RMSE s | 90% coverage | Mean interval width s | Brier >10s |
|---|---:|---:|---:|---:|---:|---:|
| Pooled lognormal | 2.234 | 2.071 | 4.909 | 84.07% | 7.568 | .05250 |
| Bayesian causal | 1.950 | 1.881 | 4.930 | 91.76% | 6.778 | .04849 |
| Ridge history | 1.956 | 1.917 | 4.951 | 87.36% | 6.280 | .05247 |

Ridge improved pooled mean-point MAE but not RMSE; Bayesian causal performed slightly better than ridge on both point-error metrics in this split, and better coverage/Brier. Held-out extreme 65 s remains; only 9/182 targets exceed 10 s. Ridge predicts mean probability .0759 vs observed rate .0495, indicating imperfect calibration. Cold ridge mean-point MAE 3.755 s (n=4) vs 1.915 s with history (n=178). Do not equate row counts with independent experimental samples. This negative/neutral outcome is retained; don't retune on held-out metrics.

## Artifacts and reload contract

- `validation/results/timing_ridge_20261221/model.json`: training workers/count, exact extracted training hash, training CSV hashes, selected alpha, fill, means/scales, coefficients, residual variance and feature schema. Canonical model SHA-256 `fac6dfe6dafb83d41fd0ba7330b6dc8acb762064f79799737e3791fe1cb33cbf`; file SHA-256 `3c3203eab014cb7bc525b89331b9a261a5649697a75689c5113b867c9352b13b`.
- `validation/results/timing_ridge_20261221/evaluation.json`: split/input/code fingerprints, all candidate development CV scores, 182 individually indexed predictions, partition and session metrics, versions, artifact reload parity check. The 3 prediction parity samples (empty, two intervals, six intervals) exactly matched after JSON export/reload.
- `learning/timing_regression.py`: `RidgeTimingFit.load`, `.predict(history_s)`, `.exceedance_probability(history_s, threshold_s)`. Registry integration point `register_timing_predictor(registry)` exposes the trusted factory `predictor/ridge_timing_history@1` with embedded artifact parameter and requires explicit observation channel `completed_timing_proxy_history_s`. No runtime imports from config paths/no executable deserialization. The new factory is deliberately not wired into `CollaborationSession` yet; public proxy scale vs simulated task-duration scale needs explicit normalization and task-specific evaluation. Do not use raw proxy as physical duration or infer failure rates. The existing Bayesian performance estimator remains default.

## Reproduction

From Studio project root in installed `.venv`:

```powershell
.\.venv\Scripts\python.exe validation/train_timing_predictor.py --output validation/results/timing_ridge_replay_unique
.\.venv\Scripts\python.exe -m pytest tests/test_learning_timing.py tests/test_human_behaviour.py tests/test_performance_observation.py -q
```

Python 3.12.5 / NumPy 2.5.5. No new dependencies or network access. Output directory must not exist. Six dedicated tests passed in 1.05 s; combined 22 passed in 1.45 s. Tests include manifest tampering, fixed dataset split, overlapping & future/current labels, poison holdout rows and hash without changing fit/scaling/CV, artifact/registry reload, malformed artifacts/invalid numerical history, per-row metrics and probability bounds. Results generated from real acquired CSVs, not synthetic or mocked dataset.
