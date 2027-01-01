# HRC Lab Studio — research workstation guide (development build 0.1.0)

Read `STATUS.md` for the authoritative acceptance state. This is a native Python/MuJoCo/Qt simulator running from the existing Windows development environment, not a finished installer. `../hrc-lab` remains the v1.0 discrete-event baseline. Neither simulator is a real robot controller, a certified safety tool or a validated biomechanical model.

## Use the desktop

Open `Launch-FullAssembly.cmd` from the project root for the eight-task physical reference. Start, pause, single-step and reset share one authoritative simulation clock. Inspect task status, reservations, authority/proposals, motion, safety events and the native scene. Speed selection affects requested wall playback only; slow machines may fall behind without skipping physics steps. Keep independent experiment workers modest if working interactively. Avoid the early unguarded reference presets for a first demo; those preserve negative safety findings.

| Launcher | What it demonstrates |
|---|---|
| Launch-FullAssembly.cmd | Native A1–A8 guarded sequence and final synthetic contact/geometry inspection |
| Launch-TailOverlap.cmd | Scoped full assembly with validated A1 retreat/A2 prepare overlap only |
| Launch-Handover.cmd | Support-mediated fixture transfer, not direct hand-to-hand exchange |
| Launch-Intrusion.cmd | Native moving obstacle slowdown, protective stop, retry |
| Launch-AdaptiveLeadership.cmd | Authority change after an observed interruption |
| Launch-Reassignment.cmd | Alternate feasible executor after a failed attempt |
| Launch-WorkerPacing.cmd | Physically applied bounded synthetic worker pace |
| Launch-MLPredictor.cmd | Causal timing-proxy-assisted decisions |
| Launch-PPO.cmd | Native evaluation of policy trained in a synthetic surrogate |
| Launch-CombinedScenario.cmd | First-close actuator fault, absence and uncertain observations |

Use Project > Open project to load versioned JSON; Project settings allows an edited draft to be validated before replacement. Choose authority via `scene.parameters.authority_mode` OR the `models.authority` registration, never both. Edit a copied config and keep the original for reproducibility. An absent workflow or missing part must remain a truthful incomplete/censored outcome. The simulated supervisor always takes precedence over policy scores. At the horizon, unresolved physical custody can legitimately retain reservations; never treat this as successful recovery.

## Research workflow

From `C:\HRC\hrc-lab-studio` in PowerShell:

```powershell
$env:PYTHONPATH=(Resolve-Path src)
.\.venv\Scripts\python.exe -m hrc_studio validate configs/assembly_collaboration_full.json
.\.venv\Scripts\python.exe -m hrc_studio run configs/foundation.json --steps 1000
.\.venv\Scripts\python.exe validation/verify_collaboration.py configs/assembly_collaboration_guarded.json validation/results/my_guarded_trial.json
.\.venv\Scripts\python.exe validation/run_matched.py configs/matched_allocation_pilot.json runs/my_matched --workers 2
.\.venv\Scripts\python.exe validation/export_matched.py runs/my_matched runs/my_export
.\.venv\Scripts\python.exe validation/analyze_matched.py runs/my_matched runs/my_analysis
```

Choose fresh filenames and directories. Do not change source/assets/data or dependency versions during a run. Check the manifest, output completeness, hashes, and all technical failures. Use `pause.request` in the run directory to request cooperative pause (partial episodes restart from their exact seed). Confirm runner has exited before `--resume` or removing a stale lock. Research > matched experiments offers the desktop workflow; Research > Recorded experiment replay opens a settled matched manifest with compatible sampled physical frames. Replay is recorded physical poses, not a restart checkpoint. Export relational data and verified analyses rather than extracting values from screenshots.

## Scientific interpretation

Separate the physical truth and private worker samples from public observations, predictions and policy decisions. Preserve all terminal cases, including unsuccessful and technical failures. Distinguish configuration-supported tasks from full A1–A8 success. Pair same scene, capability mask, disturbances and seeds within blocks; do not combine incompatible layouts or native source fingerprints. See `validation/final_evaluation_protocol_20261221.md` for the final pilot, `validation/reference_matrix_20261221.md` for engineering reference acceptance, `docs/provenance.md` for assets/data and `validation/acceptance.md` for verification gates. Simulation seeds are not human participants. Data are timing proxies, not measured psychological fatigue, trust or authority. Keep simulation evidence separate from empirical studies. Negligible variance with tiny sample sizes does not prove population equivalence or significance.

## Developer and model extension

The kernel uses `config.py`, `registry.py`, `session.py`, `collaboration.py`, fixed-step `core/` and MuJoCo `physics/`. Task/resource admission and safety are in `task/`; `robot/` and `human/` own physical controllers. `observation/` and public immutable contracts mediate the decision boundary. `decision/` provides interchangeable baseline, risk, retry-lookahead and authority logic; `learning/` has trained timing and PPO plugins. `experiments/` freezes configs, workers, results and analytics; `ui/` renders and drives sessions without creating a second physics kernel.

A new policy should implement the `AllocationPolicy` public `choose(observation, belief, candidates, leader_id)` contract and return a complete `Decision` with one entry per trusted candidate and unchanged feasibility/rejection reasons. For a minimal trusted registration, follow `register_baselines` in `decision/baselines.py` and `tests/test_registry.py` or `tests/test_adaptive_authority.py`. Register a new explicit ID/version using `ModelRegistration(role, id, version, factory, validate, required_observations=..., output_units=...)` and add it to the native registry construction inside `CollaborationSession` when actually installed. Config JSON only selects installed registrations; it cannot dynamically load Python. Implement parameter validation, independent analytic tests, unknown/malformed input rejection, no-state-leakage, deterministic ties and shared-mask tests, then run native integration and update model card. Include required observations and output units; never provide plugins raw native world state or future randomness. Do not change physics or reward to force a preferred research conclusion.

## Regression and diagnostics

```powershell
$env:PYTHONPATH=(Resolve-Path src)
$env:QT_QPA_PLATFORM='offscreen'
.\.venv\Scripts\python.exe -m pytest -q tests --junitxml=validation/results/my_regression.xml
.\.venv\Scripts\python.exe validation/audit_decision_branches.py validation/results/my_branch_audit.json
.\.venv\Scripts\python.exe validation/stress_lifecycle.py validation/results/my_lifecycle.json --cycles 9 --ticks 1500
.\.venv\Scripts\python.exe validation/verify_provenance.py
.\.venv\Scripts\python.exe -m pip check
```

Offscreen Qt still executes native rendering but not Windows compositor/input latency. For actual live performance use `validation/benchmark_desktop.py`. Lifecycle stress executes real native prefixes and repeated project open/reset/close with state parity; it does NOT replace continuous eight-hour endurance. The branch audit measures conditional bytecode outcomes under CPython 3.12, not coverage.py source coverage. An independent clean-machine installer test, long soak, public redistribution review and user release review remain separate. If application launch fails, inspect errors, ensure the existing venv and GPU drivers are available and validate the selected config. Do not overwrite or delete prior runs. The earlier private offline-development source-and-wheel kit is a frozen prototype only (`docs/offline_development_kit.md`); the user deferred installation kit completion.
