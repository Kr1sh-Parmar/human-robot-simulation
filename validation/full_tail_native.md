# Full native v2 tail-overlap validation — 2026-12-21

**Result: accepted for seed 42 and the bounded A1-retreat/A2-admission profile.**
This is a nominal full-assembly run, not a certified safety demonstration or a claim that arbitrary simultaneous task execution is safe.

## Reproduction and provenance

The run used a frozen copy of the source, assets, data and configs at `C:\HRC\tmp\studio_tail_full_20261221`. The validator `validation/verify_full_tail.py` ran in the copied package and used the unchanged `configs/assembly_collaboration_tail_overlap.json` (seed 42, 2 ms authoritative physics steps, bounded concurrency only, 180000 tick ceiling). All 174 hashed input/code files in the report (including the validator) matched at start and end. Python 3.12.5, MuJoCo 3.3.7, NumPy 2.5.5. Wall time was 352.089 s on a parallel development workload.

To reproduce from the frozen snapshot with a new result filename:

```powershell
cd C:\HRC\hrc-lab-studio
$snapshot='C:\HRC\tmp\studio_tail_full_20261221'
$env:PYTHONPATH="$snapshot\src"
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
.\.venv\Scripts\python.exe -u "$snapshot\validation\verify_full_tail.py" "$PWD\validation\results\collaboration_full_tail_replay.json"
```

The validator samples the native authoritative update loop, measuring the seven Panda arm joints (identified by names, not presumed index order) and the human hand position. These measurements are only collected during a tick with both controllers prepared. It rechecks every final A8 component placement on the native snapshot after episode termination. It accepts only a complete eight-task ledger, all eight independent terminal part checks passed, no active controllers or reservations, nonzero substantial simultaneous displacement, no supervisor events, and unchanged input hashes. An unsuccessful normal terminal episode is retained rather than written as a pass. It does not change controller logic or safety parameters.

## Results

| Metric | Value |
|---|---:|
| Final tick | 93,896 |
| Simulated/native time | 187.792 s |
| Task successes (all first attempt) | 8/8 |
| Terminal physical part checks | 8/8 |
| Safety supervisor events | 0 |
| Active controllers/reservations at terminal | 0/0 |
| Minimum monitored separation (full episode) | 234.679 mm |
| Minimum sampled separation (overlap, capped) | >=250 mm |
| Both-controller prepare ticks | 685 (1.370 s) |
| Simultaneous measured displacement ticks | 43 (0.086 s) |
| Simultaneous substantial displacement ticks | 40 (0.080 s) |
| Maximum Panda joint vector step over overlap | 0.002784887 rad |
| Maximum wrist displacement over overlap | 0.002955883 m |

The threshold for displacement is >1e-7 in both channels; substantial displacement is joint vector norm >2e-5 rad AND hand motion >1e-4 m. Shared prepare ticks include native settle/dwell and are not all simultaneous continuous motion. The overlap clearance is a sampled lower bound at the 250 mm measurement cap, not the uncapped minimum or proof about unobserved substep geometry. Full-run minimum is under the cap and is the sampled monitor value. The supervisor retained its existing constraints. A2 was admitted at tick 10775 after the A1 retreat corridor proof; both attempt reservations were released by tick 20282. All later operations are exclusively admitted.

| Task | Executor | Completion tick | Attempt elapsed (s) |
|---|---|---:|---:|
| A1 | human | 11711 | 22.672 |
| A2 | robot | 20282 | 19.014 |
| A3 | robot | 27824 | 15.048 |
| A4 | robot | 35570 | 15.490 |
| A5 | robot | 50803 | 30.456 |
| A6 | human | 65511 | 26.122 |
| A7 | robot | 87503 | 43.956 |
| A8 | human | 93396 | 9.342 |

The terminal assembly check after the final 500-tick verification period returned eight independent positive physical predicates (`base`, `left_block`, `right_block`, `tab_1`, `tab_2`, `insert_1`, `insert_2`, `cover`). The report's terminal state SHA-256 is `2cb524bbfcfb1401d7ebcb108684ec7e2690944cf8a20c601a5f5f514911928d`.

Report: `validation/results/collaboration_full_tail_seed42_20261221.json`.

## Interpretation and limitations

- This extends the previous A1/A2-only checkpoint to all eight tasks. It verifies the exact tested narrow overlap; unrestricted shared-volume concurrency, variation across seeds/parts/worker trajectories, and disturbance recovery under this condition remain open.
- The previously verified guarded sequential reference completed in 196.462 s. The new run is 8.670 s shorter in elapsed simulation time, but schedule order, chosen executor(s), and parking overhead also differ. This is not a matched causal estimate of concurrency's benefit and should not be reported as such.
- The human avatar and final inspection remain simulated. Support-mediated staged handover admission and recovery are separate workstreams, not exercised by this profile.
