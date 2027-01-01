# Gymnasium interoperability — Phase 7C

## Installation and usage
The native simulator and original NumPy PPO implementation do not require
Gymnasium. Optional dependencies Gymnasium 1.0.0, cloudpickle 3.1.3 and
farama-notifications 0.0.6 were installed successfully into the project
virtual environment using standard pip. Reproduction from the project root:

    .\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
    .\.venv\Scripts\python.exe -m pip install -r requirements-gymnasium-lock.txt
    .\.venv\Scripts\python.exe -m pytest -q tests/test_gym_adapter.py tests/test_rl_ppo.py
    .\.venv\Scripts\python.exe validation/verify_gymnasium_adapter.py validation/results/new_gym_check.json

The optional pyproject extra is also available as hrc-lab-studio[gymnasium].
The checker output path must be new (existing results are not overwritten).

Example masked Gymnasium consumer:

```python
from hrc_studio.learning.gym_adapter import AllocationGymEnv

env = AllocationGymEnv()
env.action_space.seed(42)
obs, info = env.reset(seed=42)
done = False
while not done:
    action = env.action_space.sample(mask=obs["action_mask"])
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
env.close()
```

## Contract
- Actual gymnasium.Env, Discrete(6) and Dict observation spaces:
  features (6×9 float64, [0,10]), action_mask (6 int8 binary values).
- Stable action order as PAIRS in learning/rl_env.py. No access to private
  latent timing/reliability, future draws, native physics state or worker state.
- Reuses existing causal public beliefs and actor features. Explicit reset
  seeds match surrogate seeds; unseeded reset uses Gymnasium RNG.
- Feasible transitions, rewards, termination and task completion are identical
  to AllocationSurrogate. At most eight executed actions per episode.
- An in-range but masked action terminates with a disclosed penalty
  -(20 + 80 * remaining_tasks)/20. No underlying step, task credit, time
  advance, outcome draw or fabricated failed attempt. Terminal mask is zero;
  terminal reason is infeasible_action_rejected. Out-of-range indices raise
  ValueError. Invalid proposals are not executed even if a generic unmasked
  learner chooses one. External RL algorithms must respect the mask.
- No render modes; use native studio for physics rendering. Render check is
  inapplicable. No change to training environment dynamics or physics safety.

## Executed acceptance (2026-12-21)
- Python 3.12.5; Gymnasium 1.0.0; NumPy 2.5.5.
- Actual Gymnasium check_env succeeded (render check skipped by design).
- Targeted adapter and earlier PPO regression: **10 passed in 1.04 s**.
- pip check: No broken requirements found.
- validation/results/gymnasium_adapter_20261221.json: **400/400 exact matches**
  against the original PPO held-out evaluation (seed 50000–50399): entire
  action sequence, reward, completed tasks, completion flag, failure count,
  elapsed time. Input hashes unchanged during audit, accepted=true.
- Same completion rate 85.75% and mean reward -6.0783. Earlier PPO comparison
  already showed expected-loss superior for reward/completion. The
  interoperability check deliberately reuses those same evaluation seeds; it
  is not a new independent held-out test.

This completes the formal Gymnasium interface acceptance alongside the
previous documented PPO training/held-out evaluation and one actual native
physical inference run. It does not claim PPO was trained in MuJoCo, model
superiority, industrial safety, or compatibility with every external
algorithm. The native safety and feasibility layers remain independent of
learned scores and untouched by this adapter.
