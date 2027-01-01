# Adaptive and shared authority — Phase 6C

## Scope

The authority arbiter in src/hrc_studio/decision/authority.py evaluates separate human and robot allocation proposals with a common objective using only immutable public Observation, Belief and the trusted candidate mask. The leader is distinct from executor; a human leader may choose a robot operation or the reverse. The human proposal is synthetic: expected loss adjusted by an explicit configurable equivalent-seconds preference for human execution. It is not a measured model of real human preferences. The robot proposal is replaceable independently (default risk-sensitive allocation).

For every available leader the arbiter retains the complete proposal Decision, including blocked candidates and score/rejection traces. It rejects a plugin that changes the candidate mask or returns an inconsistent leader, tick or action. The common normalized social score uses the existing finite-distribution risk policy, with expected loss and upper-tail CVaR mixed by configurable risk_weight. Transfer cost is charged to scoreable alternatives only if authority changes from an existing human/robot incumbent. Initial assignment is not counted as a handover. The arbiter never accesses private simulator state and cannot override feasibility.

Modes:
- Fixed human/robot: preferred leader if available, otherwise an available fallback.
- Shared: compare both proposals and select the minimum common objective including switch cost; preserve available incumbent when both agree.
- Adaptive: same comparison, but require a strict improvement larger than hysteresis in normalized equivalent-seconds before replacing an incumbent with a scored proposal. If incumbent lacks a score and challenger has one, select the scored alternative.
- No available leader: explicit NoAvailableLeaderError; caller must defer safely.

Unavailable proposals are represented explicitly as absent. If both feasible leaders agree, avoid an authority switch. If there is no scoreable dispatch, retain an available incumbent or deterministic available proposal; a plugin cannot invent actions. Scores from unrelated proposal-specific preferences are never compared directly. This is local choice arbitration, not a globally optimal scheduling or authority policy.

## Interfaces

AuthorityArbiter(...).arbitrate(observation, belief, candidates, available_leaders, previous_leader_id) -> ArbitrationResult: selection (AuthoritySelection), decision (selected leader's Decision), proposals, common_evaluations, disagreement and switched. previous_leader_id may be a nonempty unassigned sentinel for initial selection. All traces support dataclasses.asdict.

register_authority_policies(registry) installs shared/adaptive version 1 using configurable human_self_preference_s, robot_mode, switch_cost_s, hysteresis_s, duration_scale_s, failure_penalty_s, risk_weight and alpha. Existing fixed authority baseline registry entries preserve their old select() contract; for the uniform proposal/arbitrate API instantiate AuthorityArbiter with fixed_human or fixed_robot. Independent proposal policy objects may be injected when assembling the trusted runtime.

## Validation

Command: .venv/Scripts/python.exe -m pytest -q tests/test_adaptive_authority.py tests/test_decision_baselines.py tests/test_decision_risk.py
Measured: 63 decision tests passed in 2.35 s (18 direct authority tests, 19 baseline and 26 risk tests). Direct authority checks: fixed/shared/adaptive, leader/executor separation, initiation versus handover, transfer/hysteresis thresholds, no available fallback, absent proposal records, agreement, missing estimate, public-only/future rejection, candidate tamper rejection and permutation invariance, hand-calculated risk-sensitive reversal (human social score 4, robot social score 7.5), configurable registry factory.

These controlled authority checks establish the local selector component. A complete simultaneous human-robot physical execution and authority-transfer experiment remains an integration requirement. Synthetic self-preference, decision transfer penalty and risk assumptions are intended to be varied during research sensitivity analyses.

