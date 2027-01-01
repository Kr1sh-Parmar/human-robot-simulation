# Phase 11B final engineering evaluation protocol (frozen 2026-12-21)

This small native **engineering pilot** tests whether fixed allocation, risk weighting and adaptive authority differ under two new held-out condition blocks, without claiming population-level inference. Existing 20261220/21 nominal and sensitivity pilots and 8C holdout are motivation only, not pooled with fresh trials. All 16 configs were constructed successfully as native sessions before launch; both matched manifests were frozen before the first trial completed. Scope: four supported tasks in the guarded sequential v1 collaboration workcell; not eight-task assembly. Physics dt is 2 ms, horizon 120,000 ticks (=240 simulated seconds). The worker parameters and faults are synthetic except for the relative timing fit described in `robustness_holdout.md`.

| Block | Model / condition |
|---|---|
| nominal | synthetic worker, initial fatigue .24 / skill .72, physical worker pace, no configured disturbances |
| disturbed | empirical relative timing worker (fit CW1–3 only; CW4 excluded), initial fatigue .46 / skill .58, worker absent 0–10750 ticks, first A2 close fault probability 1, sensor delay 113 ticks, missing .3, duration log noise .16 |

Use each of seeds 916703 and 916729, never used in the preceding recorded design sets, across all four policy variants within each block. The two blocks differ in both workers and disturbances; **do not interpret the cross-block difference as an isolated causal worker-model effect**. Test four matched variants: fixed robot / robot-first priority; fixed robot / risk-sensitive with risk weight 0; fixed robot / risk-sensitive with risk weight .5; adaptive / risk-sensitive with weight .5. Risk policy failure cost 100 equivalent seconds; independent analysis uses 10 s per failed attempt and 30 s per unfinished supported task, not the internal policy score. Compare priority vs fixed risk, fixed mean vs fixed risk (risk weight ablation), and fixed risk vs adaptive risk (authority mode contrast); default arbiter parameters remain frozen and human proposals differ by design. All candidates obey the same physical supervisor and masks within a block. Common keyed draws are matched by identifiers, but action-dependent disturbances need not occur identically if different attempts are selected.

Primary outcomes: supported-scope completion (not full assembly), time among pairs in which both complete, bounded loss for physical failure/incomplete episodes; report failed attempts, protective stops, minimum monitored separation, authority switches, retained reservations and any technical errors independently. For incomplete trials use at least the full horizon plus unfinished-task penalty, even if early termination; retain technical error rows, never fake loss. Report descriptive seed-paired means, standardized effect only if nonzero variability, 2,000 draws deterministic bootstrap intervals, empirical 90% upper tail loss. With n=2 per block these cannot establish statistical significance or stable tail estimates, and no p-values or superiority claims are planned. A larger power/precision analysis requires realistic nonzero variation; do not treat identical deterministic outcomes as a zero-width population interval. Additional baselines, full factorial, model-specific and geometry sensitivity remain future thesis studies.

Reproduce with the current source/runtime matching each manifest, fresh output directories (do not overwrite the archived runs):

```powershell
$env:PYTHONPATH=(Resolve-Path src)
.\.venv\Scripts\python.exe validation/run_matched.py configs/final_evaluation_nominal_20261221.json validation/results/evaluation_nominal_new --workers 4
.\.venv\Scripts\python.exe validation/run_matched.py configs/final_evaluation_disturbed_20261221.json validation/results/evaluation_disturbed_new --workers 4
.\.venv\Scripts\python.exe validation/analyze_matched.py validation/results/evaluation_nominal_new validation/results/evaluation_nominal_analysis_new
.\.venv\Scripts\python.exe validation/analyze_matched.py validation/results/evaluation_disturbed_new validation/results/evaluation_disturbed_analysis_new
```

Retention: manifests, per-trial hash envelopes, 2000-tick physical trajectory samples + terminal, independent analytics and human-readable results. If source changes, a new run is required. Computational parallelism never alters the physical timestep. Verify all 16 trial records and report actual outcomes regardless of direction. No claim of physiological, industrial safety or thesis novelty validation.
