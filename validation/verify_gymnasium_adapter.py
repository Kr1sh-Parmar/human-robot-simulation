"""Replay previously evaluated held-out PPO episodes through real Gymnasium."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import platform

import gymnasium
from gymnasium.utils.env_checker import check_env
import numpy as np

from hrc_studio.learning.gym_adapter import AllocationGymEnv
from hrc_studio.learning.rl_env import PAIRS
from hrc_studio.learning.rl_policy import artifact_weights

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "src/hrc_studio/learning/gym_adapter.py",
    "src/hrc_studio/learning/rl_env.py",
    "src/hrc_studio/learning/rl_policy.py",
    "validation/results/ppo_surrogate_20261221/model.json",
    "validation/results/ppo_surrogate_20261221/evaluation.json",
    "requirements-gymnasium-lock.txt",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    before = {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in SOURCES}
    base = ROOT / "validation/results/ppo_surrogate_20261221"
    artifact = json.loads((base / "model.json").read_text(encoding="utf-8"))
    evaluation = json.loads((base / "evaluation.json").read_text(encoding="utf-8"))
    actor = np.asarray(artifact_weights(artifact))
    rows = [r for r in evaluation["rows"] if r["policy"] == "ppo_surrogate"]
    assert len(rows) == 400 and len({r["seed"] for r in rows}) == 400
    env = AllocationGymEnv()
    check_env(env, skip_render_check=True)
    mismatches = []
    measured = []
    for expected in rows:
        obs, info = env.reset(seed=expected["seed"])
        actions = []
        done = False
        for _ in range(8):
            valid = np.flatnonzero(obs["action_mask"])
            action = int(valid[np.argmax((obs["features"] @ actor)[valid])])
            task, executor = PAIRS[action]
            actions.append(f"{task}:{executor}")
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            if done:
                break
        assert done
        result = {
            "seed": expected["seed"],
            "policy": "ppo_surrogate",
            "actions": actions,
            **{k: info[k] for k in (
                "total_reward", "elapsed_s", "complete", "completed_tasks", "failed_attempts"
            )},
        }
        if result != expected:
            mismatches.append({"seed": expected["seed"], "expected": expected, "actual": result})
        measured.append(result)
    env.close()
    after = {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in SOURCES}
    result = {
        "schema_version": 1,
        "scope": "synthetic surrogate interoperability; previously evaluated held-out seeds; not new independent evidence",
        "python_version": platform.python_version(),
        "gymnasium_version": gymnasium.__version__,
        "numpy_version": np.__version__,
        "gymnasium_check_env_passed": True,
        "render_check_skipped": True,
        "episodes": len(measured),
        "matched_episodes": len(measured) - len(mismatches),
        "completion_rate": float(np.mean([r["complete"] for r in measured])),
        "mean_reward": float(np.mean([r["total_reward"] for r in measured])),
        "mean_completion_time_s": float(np.mean([r["elapsed_s"] for r in measured if r["complete"]])),
        "source_hashes_before": before,
        "source_hashes_unchanged": before == after,
        "mismatches": mismatches,
        "rows": measured,
        "accepted": not mismatches and before == after,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as writer:
        json.dump(result, writer, indent=2, allow_nan=False)
    print(f"Gymnasium checker passed; exact matches: {result['matched_episodes']}/{len(rows)}; "
          f"accepted={result['accepted']}")
    if not result["accepted"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
