# Phase 7B: causal proxy-domain timing adjustment (component)

2026-12-21. Implemented in `src/hrc_studio/learning/transfer.py`, dedicated tests `tests/test_learning_transfer.py`. This is a bounded, opt-in synthetic domain-transfer hypothesis, using the frozen public timing-history model from `validation/results/timing_ridge_20261221/model.json`; see the separate `validation/learning_timing_model_card.md`. It does not establish task-specific real-world calibration or physiological inference.

## Inputs, normalization, and transfer

`CausalTimingAdjustment.adjust_with_evidence(observation, baseline, nominal)` consumes only a same-tick immutable public `Observation`, a freshly estimated `Belief` (`bayes-performance-v1` or `bayes-performance-success-v2`), and declared nominal task durations in seconds keyed `(task, agent)`. The model reads fully paired successful human outcome channels `outcome.human.TASK.ATTEMPT.duration` (seconds) and `.success` (boolean with same observation timestamp). Failed or cancelled attempts do not enter the learned history, even if real elapsed time was transmitted. Ignore robot and unrelated channels; never read latent worker state, future schedule or private draws. Existing outcome sensor controls delay/drop. Missing/incomplete human outcome bundles and malformed units/timestamps fail explicitly. Reconstruct observed history by completion tick, task, attempt; no mutable model state. A new scenario with no delivered history is cold again. Under the v1 Bayes baseline its original duration treatment is preserved; the opt-in v2 baseline separately excludes failed times from its timing estimates while preserving failure-outcome updates.

For each delivered successful human outcome, normalized tempo equals measured duration / declared nominal duration. Clip to `[0.25, 4]` by default and multiply by the trained proxy's cold-fill median (7 s). This maps relative tempo onto proxy-domain inputs only, not empirical seconds onto simulated seconds. Compare conditional predicted proxy mean and SD against the same trained model's cold mean and SD. Each Bayesian human task duration mean and SD receives the corresponding relative multiplier:

`f = clip(1 + weight*(conditional_proxy_moment/cold_proxy_moment - 1), adjustment_min, adjustment_max)`

Default weight 0.5; default multiplier bounds `[0.75, 1.25]`. Hard configuration bounds for history ratio and output adjustment are `[0.01, 10]` and `[0.1, 2]` respectively, both must include 1; weight in `[0,1]`. Bayesian moments remain in simulator seconds, and per-task heterogeneous nominals are used when normalizing incoming history. The shared normalized human tempo multiplier is applied separately to each human estimate, not a task-specific empirical learner. Fixed conditional log variance in the trained model makes mean and SD multipliers numerically equal apart from rounding. Cold or weight=0 returns the exact unmodified Bayesian belief object. Robot estimates, task feasibility, failure probabilities, controller and safety decisions are unchanged by the adapter itself. Already adjusted belief rejected to prevent compounded application. The Bayesian and learned history are correlated, and the factor is a heuristic, not an independent Bayesian likelihood or guarantee of uncertainty calibration.

## Actual component verification

Tests use genuine `OutcomeSensor`, `BayesianPerformanceEstimator`, `RiskSensitivePolicy`, the trained JSON artifact and public contracts. They prove delayed success unavailable until delivered, failure excluded from learned histories, cold/disabled parity, history normalization invariance across task nominal durations, bounded output factors, unchanged failure probabilities and robot moment entries, input causality and malformed/unknown bundle rejection, registered artifact reload, and unchanged infeasibility masks.

Synthetic decision-level fixture (not a physics run): a successful A1 report of 80 s with declared nominal 20 s is 4x normalized tempo; trained model adjusts human mean/SD by capped 1.25, leaves robot unchanged. For subsequent feasible A3:

| Estimate / score | Base | Adjusted |
|---|---:|---:|
| Human predicted mean s | 11.1210 | 13.9012 |
| Human predicted SD s | 5.4113 | 6.7642 |
| Robot predicted mean s | 12.2331 | 12.2331 |
| Human score (risk weight 0; failure penalty 10 s) | 12.1210 | 14.9012 |
| Robot score | 13.2331 | 13.2331 |
| Selected feasible action | human A3 | robot A3 |

This verifies the adapter produces real rational-policy input changes. Both A3 failure probabilities remain .1. The independent masked unsafe action receives no score in either policy evaluation. **No measured improvement in native physical assembly or real world is claimed.**

`tests/test_learning_transfer.py`, `tests/test_learning_timing.py`, `tests/test_performance_observation.py`: 18 tests passed in 1.14 s, including 6 dedicated transfer tests, and a test of accepted v2 fresh belief model identifier. Python 3.12.5; no new dependencies.

## Registration and runtime integration interface

- `register_causal_timing_adjustment(registry)` registers predictor `causal_timing_adjustment@1`, requires declared observation capability `completed_outcome_duration_success`.
- Model spec parameters: embedded trained JSON `artifact` plus optional `weight`, `history_ratio_min`, `history_ratio_max`, `adjustment_min`, `adjustment_max`. No executable path or arbitrary imports from config.
- Call freshly updated baseline Bayes, then `predictor.adjust_with_evidence(obs, baseline, nominal)` once; returns adjusted `Belief` and public-only `AdjustmentEvidence` (model fingerprint, successful sample count, clipped count, mean/SD factors and applied flag). Or use `.adjust(...)` to return only belief. No mutable model history to reset.
- Adapter component ready; runtime wiring/preset, success-only baseline, and measured native evaluation belong to separate integration work by parent. Legacy simulator defaults should remain unchanged when predictor not selected.
