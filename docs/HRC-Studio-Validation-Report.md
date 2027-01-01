# HRC Lab Studio — research development validation report

**Date:** 21 December 2026. **Status:** research source build (not a standalone installation kit). See `STATUS.md` for dated evidence and formal gate counts.

## Engineering evidence

| Area | Measured validation |
|---|---|
| Physical reference | Free fall/sliding/support tests, independent FK reference, 48 scoped robot motion segments, 100/100 isolated cover transfers |
| Full assembly | Native seed42 A1–A8 nominal guarded episode, 196.462 simulation seconds, no protective stop, all resource reservations released |
| Scoped concurrency | Verified full bounded tail-overlap profile and independent support-mediated transfer; not unrestricted concurrent motion |
| Closed loop | Actual actuator failure/retry, alternate executor, adaptive authority change after observed failure, public-information-only policy isolation tests |
| Learning | Grouped timing-proxy model, causal native predictor, trained and evaluated PPO surrogate, formal Gymnasium compatibility |
| Interactive | Guarded 3-task desktop run; 33.282 average rendered FPS; 65s observation window median 33.341 FPS, p95 frame interval 34.191 ms (640×480 offscreen Qt). Desktop can run slower than real time without changing physics dt |
| Reproducibility | Frozen source/input hashes, paired manifest and trace validation, 262 prior physical replay samples plus 500 new pose digests |
| Development dependencies | All 22 installed versions match pinned local wheel metadata; 80 Panda asset hashes and 8 public timing CSV checks verified; pip check clean. Qt notice review pending; no public redistribution claim |
| Decision audit | 127 targeted tests passed, 447/466 (95.92%) measured explicit conditional/iterator bytecode outcomes, no unexpected branch destinations, exact remaining gaps recorded; coverage.py unavailable, excludes exception edges, generator SEND and other modules. 41 new negative tests independently passed |
| Accelerated lifecycle | Two 9-cycle runs passed, 27,000 native ticks per run (headless/rendered duplicated prefixes), 72 render refreshes per run. Improved Qt deferred-delete harness: 127.82 wall seconds; closed-cycle private memory 965.6, 971.4, 999.5 MiB. Not a 60-minute or 8-hour stability test; some memory variation/growth remains |

## New Phase 11B matched scientific pilot

16/16 declared native runs executed and completed **four supported tasks**, not full eight-task assembly. Eight actuator failures were observed and recovered, zero technical failures, zero protective stops and zero retained reservations. Minimum monitored gap 238.074 mm in these simulated conditions. All 16 envelopes and 500 pose digests verified. Two new seeds under each of two blocks, same capability mask and outcomes per block, four policy variants. First-time risk/authority designs are compared with priority and no-risk variants.

| Policy | Nominal mean elapsed (s) | Disturbed mean elapsed (s) |
|---|---:|---:|
| Fixed robot priority | 98.454 | 109.454 |
| Fixed mean (risk weight 0) | 118.904 | 129.929 |
| Fixed risk (weight .5) | 118.904 | 129.929 |
| Adaptive risk (weight .5) | 118.904 | 129.929 |

Risk variants minus priority: +20.450 s nominal both seeds; +3.250 and +37.700 s disturbed (mean +20.475 s, descriptive paired bootstrap 95% interval [3.250,37.700], standardized paired loss effect .841). Zero difference for risk-weight and adaptive comparison in these profiles. Outcome trace shows priority executed A3 with robot (15.050s), other policies with human (35.492s nominal, 18.272/52.712s disturbed). All remaining realized durations largely match. This is a negative result for the proposed approach, not a failure of the software. It does not establish that humans are slower in actual workplaces. The two blocks differ in disturbance and worker model, so they do not isolate a worker-model causal effect. n=2 seeds per block cannot sustain a population superiority, equivalence, robust tail or statistical significance claim. Use more independent held-out variation, broader factorials and genuine calibration before thesis conclusions. Do not retrospectively tune on this holdout and report it as independent.

## Scope and remaining formal gates

The user requested deferral of installation kit. The earlier private offline-development prototype remains untouched. No standalone EXE, independent clean Windows installation, public redistribution clearance, 60-minute or 8-hour soak, or institutional approval of synthetic evidence is claimed. The application remains locally runnable in its existing environment. The eight-hour target was not met by the accelerated cycles; these are narrower lifecycle checks. Formal V04/V05 and user release review remain open even if the source research deliverable is complete. The v1 simulator is untouched.

## Evidence paths

- `validation/reference_matrix_20261221.md` / `validation/results/reference_matrix_20261221.json`;
- `validation/final_evaluation_protocol_20261221.md` / `validation/results/final_evaluation_analysis_20261221/evaluation.md` and JSON, CSV and offline plots;
- `validation/results/final_evaluation_nominal_20261221/` and `final_evaluation_disturbed_20261221/` raw matched manifests and hashed trials;
- `validation/results/decision_branch_audit_extended_20261221.json`, `decision_boundaries_20261221.xml`, `accelerated_lifecycle_deferred_cleanup_20261221.json`, `local_license_inventory_corrected_20261221.json`;
- `docs/RESEARCH_WORKSTATION_GUIDE.md` and `docs/provenance.md`.

**Full regression:** original 371/371 tests passed in 1074.20 wall seconds (17:54); zero failures, errors or skips in final_regression_20261221.xml. Separate 41/41 newly added boundary tests passed (0.44 s reported by pytest, no skips/errors). Current complete collection 412 tests; the two disjoint successful suites cover all 412. The 127-test coverage audit overlaps these suites and is not added to the count. Final source/evidence snapshot excludes installer and dependency wheels. Formal accepted batches remain 35/37 until outstanding long soak, independent installation and user release review. Launch via `Launch-FullAssembly.cmd` within `C:\HRC\hrc-lab-studio`.

