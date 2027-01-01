# Risk-sensitive allocation — development verification

Implemented in src/hrc_studio/decision/risk.py, using only public Observation and Belief records and a separately established feasible-candidate mask. The registry exposes risk_sensitive version 1.

For each feasible dispatch, the predictive surrogate is a nonnegative two-point duration distribution matching the supplied mean and standard deviation; it is combined with an independent Bernoulli failure event. Normalized loss is (duration + failure_penalty_s × failure) / duration_scale_s. Rank locally by (1 − risk_weight) × expected loss + risk_weight × upper-tail CVaR at alpha. CVaR splits probability mass at the quantile boundary. Missing or invalid predictions do not produce a score, and infeasible actions remain rejected. Ties are deterministic.

The finite surrogate's tail is explicitly an approximation; it does not recover the exact distribution from two moments, capture dependence between failure and duration, or optimize a complete future schedule. The method is not a safety guarantee or a proven original research contribution.

Verification: .venv/Scripts/python.exe -m pytest -q tests/test_decision_risk.py — 26 passed. Includes finite distribution moment checks, independently enumerated weighted tails (30 generated distributions), hand-calculated risk-ranking reversal, missing forecasts, deterministic ties, feasibility preservation and registry construction. Further lookahead, independent objective comparisons and policy integration in the complete scenario remain pending. Batch 6B is partial.
