# Native rational executor reassignment - configured early A4 interruption

Seed42, guarded four-task v1 flexible capability set, fixed robot leadership, allocation `risk_sensitive` with failure penalty 100 s and risk weight 0.5, `duration_observation_mode=successful_only`, zero sensor delay, interruption started tick31801 for 100 ticks. This is a deliberately configured early interruption after the measured nominal A4 start (tick31800), not an independently randomized disturbance or certified safety test. A4 robot and human are both actually eligible in this specific configuration.

- A2 robot, A1 human and A3 human independently passed task verification.
- A4:1 robot selected at tick31800, candidate scores human72.793598 / robot71.681498, both feasible.
- Configured external protective stop at tick31801, A4:1 failed and safely released at tick31802 (actual attempted duration .004s). No payload custody, no fabricated success or teleport.
- Stop released at tick31925 after clear hysteresis. Failure observation causally incorporated, robot A4 score79.092992 vs unchanged human72.793598, both feasible. Actual A4:2 human dispatched at same tick31925. Leadership remains robot: executor change is distinct from authority transfer.
- A4:2 physically verified human placement at tick40831, 17.812s elapsed; terminal tick41331 =82.662 simulated s, four supported tasks completed, 1 failed attempt and 1 protective stop, 0 reservations, >=250mm monitored minimum (reporting cap), A5–A8 pending because limited capability scope. Source unchanged true, wall92.5445s.

Evidence `results/collaboration_reassign_probe_seed42_20261221.json`. From root:

    .\.venv\Scripts\python.exe validation/verify_collaboration.py configs/assembly_collaboration_reassign_probe.json validation/results/reassignment_unique.json

This verifies actual risk-informed executor reassignment and recovery in one narrow early interruption case. The large failure penalty is an experimental choice, not fitted from data; successful-time-only duration model avoids early failures reducing predicted completion time but still approximates failure and duration independence. No broad superiority, real-world safety, adaptive authority transfer or late grasp/payload recovery claim. The native geometric obstacle stop/retry case in separate profile remains evidence for physical disturbance detection.
