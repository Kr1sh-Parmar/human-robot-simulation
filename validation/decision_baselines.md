# Allocation and authority baseline verification (Phase 6A)

src/hrc_studio/decision/baselines.py implements five single-dispatch comparators plus fixed human and fixed robot authority. Both interfaces use only the public immutable Observation/Belief/ActionCandidate contracts and reject future beliefs. The candidate feasibility mask, including all trusted rejection reasons, is preserved in the decision evaluation. Infeasible and unsupported candidates receive no score and cannot be selected. Real-world safety is outside this policy layer.

| Policy ID | Selection |
|---|---|
| random_feasible | Uniform over feasible dispatch candidates, deterministic keyed RNG of run seed, tick, time and ordered eligible action IDs |
| human_first | Lowest action ID among feasible human dispatches, other eligible executors if no human action |
| robot_first | Lowest action ID among feasible robot dispatches, other eligible executors if no robot action |
| fastest | Minimum belief-mean duration divided by duration_scale_s |
| expected_loss | Minimum normalized expected duration plus one-attempt failure penalty |
| fixed_human | Human authority if available, preserve available incumbent or deterministic available fallback |
| fixed_robot | Robot authority if available, preserve available incumbent or deterministic available fallback |

Expected loss is (mean duration in seconds + failure_penalty_s * probability of failure) / duration_scale_s. Default penalty 10 seconds and scale 1 second are experimental configuration defaults rather than measured quantities. This is a one-attempt loss comparator, not the full Bayesian/tail-risk or multi-action model. Missing task/executor beliefs are explicitly unscored for duration/loss policies; they cannot be silently treated as zero. If there are no eligible scoreable dispatches, select an explicit feasible wait if offered or emit no selected action. If nobody is available to lead, NoAvailableLeaderError makes the caller defer instead of fabricating authority. Authority and physical executor are independent. Random baseline decisions are invariant to input ordering and leader ID for a fixed eligible set.

Register trusted interchangeable model factories with register_baselines(registry); ids above, version "1". Allocation params: run_seed (should be bound to the experiment seed), duration_scale_s, failure_penalty_s. Fixed authority accepts no parameters.

## Verification
From the project root:

    .\.venv\Scripts\python.exe -m pytest -q tests/test_decision_baselines.py

19 tests passed. Hand-calculated normalized losses: human mean 7s, failure 0.1, penalty 10s, scale 2s => loss 4; robot mean 3s and failure 0.8 => loss 5.5. Fastest selects robot, expected_loss selects human. A masked robot candidate with better apparent duration is never selected. Test suite verifies ties, missing forecast, invalid/private/future data, deterministic uniform sampling, independent authority/executor, fixed-authority fallback and no-authority handling, registry configuration, all rejected reasons and candidate mask from an actual initialized MuJoCo workcell TaskCoordinator. The coordinator test enables synthetic capability fixtures only to verify matching selection logic. Physical task capability, actual closed-loop experiments, authority transfer hysteresis, uncertainty-aware beliefs and risk-sensitive planning require subsequent phases.

Combined with the IK margin extension tests: 36 passed (1.97 s). No STATUS.md changes by this workstream.
