"""Gymnasium API for the *synthetic* HRC allocation decision layer.

This is not a MuJoCo learning environment. The simulator's existing public
observation -> feature conversion and hard feasibility mask are reused.
Gymnasium is an optional research dependency, not a native studio dependency.
"""
from __future__ import annotations

try:
    import gymnasium as gym
except ModuleNotFoundError as exc:
    if exc.name == "gymnasium":
        raise ImportError(
            "Gymnasium interoperability requires the optional package: "
            "python -m pip install -r requirements-gymnasium-lock.txt"
        ) from exc
    raise

import numpy as np

from .rl_env import (
    AllocationSurrogate, FAILURE_PENALTY_S, TERMINAL_MISSING_PENALTY_S, SCALE_S, TASKS,
)
from .rl_policy import FEATURES, action_features


class AllocationGymEnv(gym.Env):
    """Bounded, masked Gymnasium environment using the same surrogate as PPO.

    Observation: actor feature matrix + binary feasibility vector. Feature
    rows use a stable six-action ordering. The mask comes from public task
    status/capability only; no episode latent variables or future draws.
    Action: Discrete(6). Callers should sample with the action mask. Standard
    Gymnasium agents may still propose any in-range action: an infeasible
    proposal ends the episode with an explicit penalty and no task execution.
    """
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.render_mode = None
        self._core = AllocationSurrogate()
        self._terminated = True
        self.action_space = gym.spaces.Discrete(self._core.action_count)
        self.observation_space = gym.spaces.Dict({
            "features": gym.spaces.Box(
                low=0.0, high=10.0,
                shape=(self._core.action_count, len(FEATURES)),
                dtype=np.float64,
            ),
            "action_mask": gym.spaces.MultiBinary(self._core.action_count),
        })

    def _observation(self, state, *, terminal=False):
        features, mask = action_features(*state)
        if terminal:
            features = np.zeros_like(features)
            mask = np.zeros_like(mask)
        return {
            "features": features,
            "action_mask": mask.astype(np.int8),
        }

    @staticmethod
    def _info(info, observation, *, invalid_action=False, terminal_reason=None):
        return {
            **info,
            "action_mask": observation["action_mask"].copy(),
            "invalid_action": invalid_action,
            "terminal_reason": terminal_reason,
        }

    def reset(self, *, seed=None, options=None):
        if options:
            raise ValueError("AllocationGymEnv does not accept reset options")
        super().reset(seed=seed)
        # Explicit seeds retain parity with the pre-existing surrogate. Without
        # a seed, Gymnasium's RNG supplies an independent deterministic stream.
        core_seed = int(seed) if seed is not None else int(
            self.np_random.integers(0, 2**63)
        )
        state, info = self._core.reset(seed=core_seed)
        self._terminated = False
        obs = self._observation(state)
        return obs, self._info(info, obs)

    def action_masks(self):
        """Return a copy of the current mask for masked-policy libraries."""
        if self._terminated:
            return np.zeros(self._core.action_count, dtype=bool)
        return self._core.info()["action_mask"].copy()

    def step(self, action):
        if self._terminated:
            raise RuntimeError("reset is required before step or after termination")
        if not self.action_space.contains(action):
            raise ValueError("action outside declared Discrete action space")
        action = int(action)
        if not self.action_masks()[action]:
            # No call to core.step: do not execute the infeasible action,
            # sample private outcomes, or increment task credit/elapsed time.
            self._terminated = True
            info = self._core.info()
            missing = len(TASKS) - info["completed_tasks"]
            reward = -(FAILURE_PENALTY_S + TERMINAL_MISSING_PENALTY_S * missing) / SCALE_S
            obs = self._observation(self._core.state(), terminal=True)
            info["total_reward"] += reward
            return obs, float(reward), True, False, self._info(
                info, obs, invalid_action=True, terminal_reason="infeasible_action_rejected"
            )

        state, reward, terminated, truncated, info = self._core.step(action)
        self._terminated = terminated or truncated
        obs = self._observation(state, terminal=self._terminated)
        reason = None
        if self._terminated:
            reason = "tasks_complete" if info["complete"] else "no_feasible_actions"
        return (
            obs, float(reward), bool(terminated), bool(truncated),
            self._info(info, obs, terminal_reason=reason),
        )
