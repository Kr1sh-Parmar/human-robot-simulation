"""Real Gymnasium checker plus native surrogate equivalence/regression checks."""
import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

from gymnasium.utils.env_checker import check_env
from hrc_studio.learning.gym_adapter import AllocationGymEnv
from hrc_studio.learning.rl_env import AllocationSurrogate
from hrc_studio.learning.rl_policy import action_features


def test_real_gymnasium_checker():
    env = AllocationGymEnv()
    check_env(env, skip_render_check=True)
    env.close()


def test_masked_episode_matches_core_and_declared_spaces():
    for seed in range(16):
        env, core = AllocationGymEnv(), AllocationSurrogate()
        obs, info = env.reset(seed=seed)
        state, expected_info = core.reset(seed=seed)
        while True:
            assert env.observation_space.contains(obs)
            features, mask = action_features(*state)
            np.testing.assert_array_equal(obs["features"], features)
            np.testing.assert_array_equal(obs["action_mask"], mask)
            np.testing.assert_array_equal(env.action_masks(), mask)
            np.testing.assert_array_equal(info["action_mask"], mask)
            assert info["elapsed_s"] == expected_info["elapsed_s"]
            assert info["completed_tasks"] == expected_info["completed_tasks"]
            assert info["total_reward"] == expected_info["total_reward"]
            if not mask.any():
                assert info["terminal_reason"] in {"tasks_complete", "no_feasible_actions"}
                break
            action = np.flatnonzero(mask)[0]
            obs, reward, terminated, truncated, info = env.step(action)
            state, ref_reward, ref_term, ref_trunc, expected_info = core.step(int(action))
            assert (reward, terminated, truncated) == (ref_reward, ref_term, ref_trunc)
        assert core.tick <= 8
        env.close()


def test_infeasible_action_terminates_without_executing_core():
    env = AllocationGymEnv()
    obs, info = env.reset(seed=37)
    action = int(np.flatnonzero(obs["action_mask"] == 0)[0])
    prior = env._core.state()
    terminal, reward, terminated, truncated, info = env.step(action)
    assert terminated and not truncated and reward < 0
    assert info["invalid_action"] and info["terminal_reason"] == "infeasible_action_rejected"
    assert info["completed_tasks"] == 0 and info["elapsed_s"] == 0
    assert info["total_reward"] == reward
    assert env._core.state() == prior
    assert not env.action_masks().any() and not terminal["action_mask"].any()
    assert env.observation_space.contains(terminal)
    with pytest.raises(RuntimeError, match="reset"):
        env.step(0)


def test_seedless_resets_are_repeatable_after_explicit_seed():
    env1, env2 = AllocationGymEnv(), AllocationGymEnv()
    env1.reset(seed=91)
    env2.reset(seed=91)
    for _ in range(3):
        a, _ = env1.reset()
        b, _ = env2.reset()
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
    with pytest.raises(ValueError, match="Discrete"):
        env1.step(100)


def test_mask_is_compatible_with_gymnasium_discrete_sampling():
    env = AllocationGymEnv()
    env.action_space.seed(123)
    obs, info = env.reset(seed=52)
    for _ in range(8):
        a = env.action_space.sample(mask=obs["action_mask"])
        assert obs["action_mask"][a]
        obs, _, terminated, truncated, info = env.step(a)
        assert not info["invalid_action"]
        if terminated or truncated:
            break
    else:
        assert terminated
