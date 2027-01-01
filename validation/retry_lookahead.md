# Bounded retry lookahead — Phase 6B component and native evidence

## Declared research decision

`RetryLookaheadPolicy` (`allocation/retry_lookahead@1`) provides a two-stage, receding-horizon allocation model in addition to the existing greedy one-step expected loss and CVaR models. Its only inputs are immutable public `Observation`, `Belief`, trusted `ActionCandidate` mask and leader ID. It does not simulate private physical state, invent hypothetical feasibility, use future outcome reports, allocate leadership, or authorize a future dispatch.

For each currently scoreable first action `a` (one task/executor), enumerate every currently scoreable same-task candidate `b` as a *conditional backup* if first attempt `a` fails, safe recovery completes, and a fresh scheduler check later admits the backup. The action itself is permitted as a backup. No cross-task, blocked, busy or unvalidated candidate is forecast to become feasible. The known `max_attempts` is a configuration parameter (2 in the native collaboration coordinator). `TaskObservation.attempt` counts already dispatched attempts; a first attempt at count `n` and a planned retry use `n+1` and `n+2`. If no second attempt remains, observed status is not pending, task observation is missing, or the first predicted failure probability is zero, the policy reduces to the one-stage risk model. All presently feasible candidates remain unchanged; rejected or unscoreable candidates receive no score.

Each public duration mean and SD uses the existing nonnegative moment-matched two-point law. Each predicted failure is independently Bernoulli. For first duration `T_a`, failure `F_a`, backup duration `T_b` and backup failure `F_b`, the dimensionless loss of the complete contingent plan is:

- No backup: `(T_a + c F_a) / s`.
- Backup: `(T_a + F_a [c + r + q I(a_executor != b_executor) + T_b + c F_b]) / s`.

`s > 0` is a duration normalization in seconds, `c` is the configured penalty in equivalent seconds **per failed attempt**, `r` is modeled recovery overhead, and `q` is modeled reassignment overhead. All costs are nonnegative. We compute the full Cartesian branch distribution (at most ten atoms), using no Monte Carlo samples. Minimize `(1-w) E[L] + w CVaR_alpha(L)` over backup options and then over first actions, where the existing finite CVaR implementation splits a boundary atom fractionally. Numerical ties at 1e-12 absolute/relative tolerance use lexicographic action IDs, then backup IDs. `trace()` retains all exact plan pairings and probability mass, and `Decision.evaluations` records the preferred complete-plan mean, tail and risk score for each first candidate. `Decision.reason` records preferred conditional backup IDs and missing/invalid context. Only the first candidate can be returned. No future reservation or motion command is generated.

The estimates are held fixed in the hypothetical continuation; the actual scheduler assimilates fresh observations before its next decision. This is a bounded single-task retry forecast, not a task-network optimizer or global POMDP, and not guaranteed to improve team performance. Safe recovery/readmission, duration/error independence and stationary attempt forecasts are explicit assumptions, not empirical facts. Costs and `max_attempts` are explicit experiment settings; coordinator and policy budgets must agree (native CollaborationSession enforces 2). The arbiter's independent common objective remains its preexisting one-step risk objective. To isolate this policy's rankings use fixed robot authority; adaptive authority may still choose the human proposal using its common one-step objective. This preserves comparability and deliberately avoids silently changing the authority model.

## Exact and regression tests

`tests/test_retry_lookahead.py` independently enumerates 32 equal-mass scenarios per reference law, including unused hypothetical backup draws on successful branches; checks the exact mean and fractional upper-tail CVaR at six alpha values for same-agent and reassigned retries. It checks a real finite ranking reversal: with single-step expected losses robot 3.5 and human 4, the two-attempt robot plan's expected loss is 4.025 (human certain completion remains 4), so expected-value lookahead selects human. Also tests alternative backup selection under tail risk, order-independent ties, exclusion of rejected and cross-task backup options, exact one-stage fallback on final attempt or absent context, malformed/future beliefs, no scoring after backup overflow, registry construction, and mask preservation.

Command from project root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_retry_lookahead.py tests/test_decision_risk.py tests/test_adaptive_authority.py
```

Observed **66/66 passed in 0.31 s** (combined new lookahead + existing finite risk and authority tests). No full-suite claim.

## Native guarded intrusion-retry checkpoint (seed 42)

`configs/assembly_collaboration_retry_lookahead.json` uses the existing physical intrusion workcell, same native safety supervisor, fixed robot authority, and the new registered allocation policy. All other presets/defaults are preserved. Replayed against an isolated source/assets/config/data copy `C:\HRC\tmp\studio_retry_lookahead_20261221`; exact SHA-256 manifest of full package Python source, assets, config, and verifier retained in `validation/results/retry_lookahead_intrusion_checkpoint_seed42_20261221.json`. Native MuJoCo and authoritative 2 ms timestep. The validator reads existing scheduler belief snapshots only; it never calls the observation pipeline outside its normal cadence. All nine checkpoint checks passed (6.69 s wall runtime), file hashes unchanged:

| Tick | Native/observed evidence |
|---:|---|
| 300 | A2 robot dispatch admitted; current score 37.077586, conditional retry A2:robot; public failure prior 0.1 |
| 730 | Independent safety supervisor reduces motion reference speed |
| 930 | Physical intrusion reaches stop threshold; protective stop, 99.5 mm obstacle gap |
| 931 | Actual first attempt failed and released, duration 1.262 s |
| 950 | Delayed outcome not yet available (delivery at 951); belief still 0.1 |
| 975 | First normal scheduler observation after delivery; failure posterior 2/11 = 0.181818... |
| 1083 | Actual safe resume event following retreat and hysteresis |
| 1100 | Fresh admitted second dispatch after release; one remaining attempt, backup omitted, score 10.751558 |
| 1101 | Deliberately end checkpoint, actual A2 second attempt has begun; not terminal or full task completion |

The first attempt's backup was forecast, but not automatically executed: the second selection occurs only after the native obstruction clears and resource release/readmission succeeds. A2 has only the validated robot capability in this scenario, so this is retry re-decision rather than evidence of executor switching, adaptive authority benefit, or improved task outcomes. No masked candidate received score. The current independent Bayesian estimator consumes attempted elapsed duration indiscriminately; the failed interrupted attempt is very short, causing predicted mean to fall from 20.0178 s to 4.1755 s despite failure probability increasing. This confounds underlying completion-speed belief with censored failure duration. It should be addressed by a competing-risk or outcome-conditioned duration model before interpreting absolute success-time predictions. The lower retry score here is **not** evidence of improved physical performance. A full terminal lookahead run, multi-seed matched comparisons and real alternative-executor physical reassignment remain pending.

Repeat from project root (choose a fresh output path; no original report overwrite):

```powershell
.\.venv\Scripts\python.exe validation/verify_retry_lookahead.py validation/results/retry_lookahead_replay_unique.json
```

For concurrent development copy sources/assets/config/data and the verifier into a frozen directory first, set `PYTHONPATH` to that snapshot's `src`, and run its verifier with an absolute or project-relative new report filename. This ensures reproducibility while other streams edit code.
