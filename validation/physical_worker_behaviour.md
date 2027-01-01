# Physical worker behaviour bridge - design and evidence

Date: 2026-12-20. Scope: opt-in synthetic worker pace integration for native kinematic human motion; no claim of human biomechanical validity.

## Mechanics and boundary

`PhysicalWorkerRuntime` receives either existing registry-compatible `human_behaviour` model (`synthetic_worker` / `empirical_timing_worker`) or a trusted compatible plugin. It owns one private immutable worker state, keyed seed, current authoritative tick and one active attempt. At episode initialization it applies the existing configured availability and a single episode-keyed absence draw. At actual dispatch it uses the model's task/attempt-keyed sample, with no random draws in the tick loop.

The worker reference cap is `clip(nominal_duration_s / sampled_duration_s, min_speed_factor, 1)`. Default floor is 0.25; it bounds worker pace only and does not override a stricter safety limit. The motion command factor is `min(worker_reference_factor, safety_factor)`. The existing native bounded human pose sampler subdivides displacement at its physical update interval. Zero cap is a cancel/hold signal, not a legal moving-reference setting. Faster-than-nominal samples cannot exceed the validated motion limit. This mapping is a synthetic modelling choice rather than a measured fatigue-speed law. It does not guarantee realised task time equals the sampled duration because path distances, dwell, collision checks, release and verification retain their native behaviour. It changes actual trajectories over elapsed simulation time, not just displayed time or an independent synthetic timer.

State evolution occurs exactly once per native tick, including settle, idle, safety-stop and final verification ticks. A prepared human controller tick (including its built-in grasp/release dwell) counts as synthetic unit workload; otherwise rest. A verified successful attempt grants one zero-elapsed-time practice credit. No credit for unsuccessful attempts. Sampled Bernoulli error is preserved only as a private counterfactual diagnostic (`sampled_error_applied=False`) pending an explicitly grounded fault-injection/recovery scenario; it never flips a physically verified success or grants a fabricated failure.

The runtime's private records contain latent start/end state, private sampled duration/error and actual independent outcome; only the private offline research trace may contain these. Ordinary decisions receive observed availability, task/agent reports and delayed/noisy/missing `OutcomeSensor` reports of actual elapsed duration and physical success. This is a trusted-plugin API boundary, not an adversarial process sandbox.

## Scheduler integration contract

1. Construct runtime from chosen behaviour model, episode seed, backend `dt_ns` and starting tick, using an opt-in preset so verified legacy experiments remain comparable.
2. Every human dispatch calls `begin_attempt(task_id, attempt_number, nominal_duration_s, tick=backend.tick)`. Do not forward sampled duration, error or pace to allocation/authority policies.
3. Before each human motion command call `motion.set_speed_factor(runtime.speed_factor(safety_limit))` if safety permits motion. Zero means cancel/hold instead. Never overwrite the stricter safety cap later in the same tick.
4. After each and every authoritative `backend.step()`, call `advance_tick(tick=backend.tick, working=human_prepared_this_step)`. Clear working when a supervisor cancels/rolls back the pending command. Startup and idle ticks always use `False`.
5. Independent scheduler/coordinator verifies physical completion. Call `end_attempt(..., tick=backend.tick, success=actual_success)` exactly once when submitting the actual attempt outcome. Use measured scheduler elapsed time, not model duration, for `OutcomeReport` (existing sensor requires >0). No fabricated outcome or completion on a sampled error.
6. Expose `available` and allowed observation fields only; append `private_records()` in a separate evaluator-only record. Reset runtime on scene reset.

## Verification

Command: `.venv/Scripts/python.exe -m pytest -q -s tests/test_physical_worker.py`.

Tests cover keyed replay of public-data timing proxy model, worker cap and independent stricter safety limit, tick monotonicity, unavailable actor refusal, failure versus success practice credit, delayed causal outcome observation and independently checked actual A1 placement under different private pace draws. All four dedicated tests passed in 127.43 s. An initial test run caught an incorrect test-only belief field name, corrected before the final passing run.

### Measured native A1 comparison

Same human workcell, task A1 and deterministic model CV=0, skill=1, seed12, nominal20 s. Fatigue gain2; initial fatigue0 versus0.5 gives pace1 versus0.5. Both tests start from the original source position, move and grasp using the actual native articulated surrogate, release and then require 250 consecutive verified physical placement ticks. No hidden pose/velocity resets or scaled physics time. The task coordinator is represented by the independent physical predicate test, not a full integrated assembly episode.

| Measure | Nominal worker pace | Lower worker pace |
|---|---:|---:|
| Motion reference | 1.0 | 0.5 |
| Actual simulated elapsed including independent verification | 22.670 s | 44.290 s |
| Physics ticks | 11,335 | 22,145 |
| Consecutive final placement verification | 250 ticks | 250 ticks |
| Max sampled elbow/wrist command displacement | 0.003000 m | 0.001501 m |
| Actual outcome | Physical success | Physical success |

The deterministic tests intentionally set the synthetic error probability to 1, and still record actual native success, demonstrating that unimplemented abstract error injection does not counterfeit failure. Real duration differs from sample 20/40 s as intended (native travel and dwell). Native motion command checks use numerical tolerance; reported max displacement rounded above. Neither pace profile establishes real-human fatigue dynamics or equal success rates over population variation.

Adjacent regression: `.venv/Scripts/python.exe -m pytest -q tests/test_human_behaviour.py tests/test_performance_observation.py tests/test_speed_scaling.py`: 21 passed in 16.22 s. Both model alternatives remain replaceable without modifying the physics backend. Full integrated guarded scenario validation is owned by the scheduler stream.
