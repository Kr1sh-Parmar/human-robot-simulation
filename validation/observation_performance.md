# Causal observation and performance estimation
Development validation, 2026-12-18.

## Interface and assumptions
OutcomeSensor accepts completed, timestamped attempt reports from trusted execution code, never private worker state or future outcome samples. Whole outcome bundles are optionally delayed/dropped using independent keyed random streams. Recorded duration may include configured multiplicative log noise. A policy receives immutable Observation records with declared channels and original measurement ticks. This implementation retains delivered history for bounded episodes; it does not infer currently unseen outcomes or expose planned actual duration.
BayesianPerformanceEstimator reads only the public Observation. It updates a Normal prior for unknown log-duration mean (known observation variance) and Beta prior on failure probability, integrating mean uncertainty into a lognormal predictive duration. Duplicate cumulative reports are idempotent. Invalid, partial or retroactively altered bundles are rejected. Separate per-agent/task priors prevent automatic transfer between unrelated tasks. No arbitrary hidden human state is estimated from timing alone.

The public timing calibration fit can initialize a relative tempo prior using prior_from_timing_fit: nominal task time times fitted median divided by training median. The public Grab-to-R1 interval may include waiting; task-specific nominal time is assumed and failure prior is synthetic. The fitted log-duration variance comes from training workers only; a floor of 1e-8 on between-worker variance keeps the estimator numerically defined. If sensor log-duration noise is enabled, the declared observation variance should include it; no automatic sensor calibration is claimed.

## Verification
Command: .venv/Scripts/python.exe -m pytest -q tests/test_performance_observation.py
Result: 6 passed.
- Delay and lack of access to future reports.
- Seeded noise/drop independent of submission order.
- Completion-time and source validation; duplicate rejection.
- Hand-calculated posterior mean and Beta probability with independent agent/task priors.
- Retroactive/partial report rejection and idempotence.
- Actual public data: CW1–3 fit unchanged when CW4 excluded from input, prior prediction matches scaled fitted prediction.

The human calibration report separately evaluates held-out workers and temporal forecasts. This observation subsystem is tested with explicit reports and public fit, but full policy-visible sensing during collaborative physical execution remains pending. Synthetic outcome dropout/noise and failure prior are experimental assumptions, not measured human reliability.
