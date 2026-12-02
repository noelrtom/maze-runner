"""Evaluate a trained Q-table and generate before/after demos.

Run from the repository root:

    python -m src.evaluate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (  # noqa: E402
    DEFAULT_REWARD_SCHEME,
    MAX_STEPS,
    Q_TABLE_PATH,
    RESULTS_DIR,
    REWARD_SCHEMES,
    SEED,
)
from src.agent import QLearningAgent  # noqa: E402
from src.environment import MazeEnv  # noqa: E402


def greedy_rollout(
    env: MazeEnv,
    agent: QLearningAgent,
    max_steps: int = MAX_STEPS,
    random_tie_break: bool = False,
) -> dict[str, Any]:
    """Run one deterministic-ish greedy episode and return its trajectory."""
    state = env.reset()
    states = [state]
    actions: list[int] = []
    rewards: list[float] = []
    total_reward = 0.0
    hit_walls = 0
    done = False

    while not done and len(actions) < max_steps:
        action = agent.greedy_action(state, random_tie_break=random_tie_break)
        state, reward, done, info = env.step(action)
        actions.append(action)
        rewards.append(reward)
        states.append(state)
        total_reward += reward
        hit_walls += int(bool(info["hit_wall"]))

    return {
        "success": bool(done and state == env.target),
        "steps": len(actions),
        "total_reward": round(float(total_reward), 3),
        "states": states,
        "actions": actions,
        "rewards": rewards,
        "hit_walls": hit_walls,
        "truncated": bool(not done and len(actions) >= max_steps),
    }


def random_rollout(
    env: MazeEnv, rng: np.random.Generator, max_steps: int = MAX_STEPS
) -> dict[str, Any]:
    """Run one uniformly random episode (the untrained baseline)."""
    state = env.reset()
    states = [state]
    actions: list[int] = []
    rewards: list[float] = []
    total_reward = 0.0
    hit_walls = 0
    done = False

    while not done and len(actions) < max_steps:
        action = int(rng.integers(env.n_actions))
        state, reward, done, info = env.step(action)
        actions.append(action)
        rewards.append(reward)
        states.append(state)
        total_reward += reward
        hit_walls += int(bool(info["hit_wall"]))

    return {
        "success": bool(done and state == env.target),
        "steps": len(actions),
        "total_reward": round(float(total_reward), 3),
        "states": states,
        "actions": actions,
        "rewards": rewards,
        "hit_walls": hit_walls,
        "truncated": bool(not done and len(actions) >= max_steps),
    }


def evaluate_random_baseline(
    env: MazeEnv,
    episodes: int = 300,
    max_steps: int = MAX_STEPS,
    seed: int = SEED,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed + 1)
    results = [random_rollout(env, rng, max_steps=max_steps) for _ in range(episodes)]
    successes = [1.0 if result["success"] else 0.0 for result in results]
    return {
        "episodes": episodes,
        "success_rate": round(float(np.mean(successes)), 4),
        "avg_steps": round(float(np.mean([r["steps"] for r in results])), 2),
        "avg_reward": round(float(np.mean([r["total_reward"] for r in results])), 2),
    }


def _metadata_for_model(model_path: Path) -> dict[str, Any]:
    config_path = model_path.parent / "training_config.json"
    if config_path.exists():
        return json.loads(config_path.read_text(encoding="utf-8")).get("metadata", {})
    return {}


def _pick_failing_demo(
    env: MazeEnv, seed: int = SEED, attempts: int = 20, max_steps: int = 90
) -> dict[str, Any]:
    """Pick a random rollout that fails, so the 'before' demo is meaningful."""
    rng = np.random.default_rng(seed + 7)
    fallback = None
    for _ in range(attempts):
        result = random_rollout(env, rng, max_steps=max_steps)
        if fallback is None or result["steps"] > fallback["steps"]:
            fallback = result
        if not result["success"] and result["steps"] >= 40:
            return result
    return fallback  # type: ignore[return-value]


def evaluate_and_save(
    model_path: str | Path = Q_TABLE_PATH,
    output_dir: str | Path = RESULTS_DIR,
    max_steps: int = MAX_STEPS,
    random_episodes: int = 300,
    seed: int = SEED,
    render: bool = True,
    interactive: bool = False,
    fps: int = 6,
) -> dict[str, Any]:
    model_path = Path(model_path)
    output_dir = Path(output_dir)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run `python -m src.train` first."
        )

    metadata = _metadata_for_model(model_path)
    reward_scheme = metadata.get("reward_scheme", DEFAULT_REWARD_SCHEME)
    rewards = metadata.get("rewards", REWARD_SCHEMES[reward_scheme])
    env = MazeEnv(
        rewards=rewards,
        reward_scheme_name=reward_scheme,
    )
    agent = QLearningAgent.load(model_path, seed=seed)

    if agent.q_table.shape != (env.rows, env.cols, env.n_actions):
        raise ValueError(
            f"Q-table shape {agent.q_table.shape} does not match maze "
            f"{(env.rows, env.cols, env.n_actions)}."
        )

    trained = greedy_rollout(env, agent, max_steps=max_steps)
    random_baseline = evaluate_random_baseline(
        env, episodes=random_episodes, max_steps=max_steps, seed=seed
    )
    before = _pick_failing_demo(env, seed=seed, max_steps=min(max_steps, 90))

    results: dict[str, Any] = {
        "trained": {
            "success": trained["success"],
            "steps": trained["steps"],
            "total_reward": trained["total_reward"],
            "path": [list(state) for state in trained["states"]],
            "actions": trained["actions"],
        },
        "random_baseline": random_baseline,
        "comparison": {
            "optimal_steps": env.optimal_steps,
            "trained_steps": trained["steps"],
            "steps_above_optimal": trained["steps"] - env.optimal_steps,
            "path_efficiency": round(
                env.optimal_steps / trained["steps"], 4
            )
            if trained["steps"]
            else 0.0,
        },
        "metadata": {
            "reward_scheme": reward_scheme,
            "seed": seed,
            "max_steps": max_steps,
        },
    }

    output_path = output_dir / "models" / "evaluation.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if render:
        from visualization.renderer import record_gif

        demos_dir = output_dir / "demos"
        before_title = (
            "BEFORE TRAINING - random policy"
            if not before["success"]
            else "BEFORE TRAINING - lucky random run"
        )
        record_gif(
            env,
            before["states"],
            demos_dir / "before_training.gif",
            title=before_title,
            total_reward=before["total_reward"],
            success=before["success"],
            fps=fps,
        )
        after_title = (
            "AFTER TRAINING - greedy policy"
            if trained["success"]
            else "AFTER TRAINING - greedy policy (failed)"
        )
        record_gif(
            env,
            trained["states"],
            demos_dir / "after_training.gif",
            title=after_title,
            total_reward=trained["total_reward"],
            success=trained["success"],
            fps=fps,
        )

        from visualization.plotter import plot_path_comparison, plot_q_values

        plots_dir = output_dir / "plots"
        plot_q_values(
            env,
            agent.q_table,
            trained["states"],
            plots_dir / "trained_path.png",
        )
        plot_path_comparison(
            env,
            before["states"],
            trained["states"],
            plots_dir / "before_after_paths.png",
        )

    if interactive:
        from visualization.renderer import play_interactive

        play_interactive(
            env,
            trained["states"],
            title="AFTER TRAINING - greedy policy",
            total_reward=trained["total_reward"],
            success=trained["success"],
        )

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained maze runner.")
    parser.add_argument("--model", type=str, default=Q_TABLE_PATH)
    parser.add_argument("--output-dir", type=str, default=RESULTS_DIR)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--random-episodes", type=int, default=300)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--fps", type=int, default=6)
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Skip GIF generation and the path/value plots.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Open a pygame window and replay the trained path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = evaluate_and_save(
        model_path=args.model,
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        random_episodes=args.random_episodes,
        seed=args.seed,
        render=not args.no_render,
        interactive=args.interactive,
        fps=args.fps,
    )

    trained = results["trained"]
    baseline = results["random_baseline"]
    comparison = results["comparison"]
    print("Evaluation")
    print(f"  optimal path length       : {comparison['optimal_steps']} steps")
    print(
        f"  trained greedy rollout    : success={trained['success']} "
        f"steps={trained['steps']} reward={trained['total_reward']}"
    )
    print(
        f"  random baseline ({baseline['episodes']} episodes): "
        f"success={baseline['success_rate']:.1%} "
        f"avg_steps={baseline['avg_steps']:.1f} "
        f"avg_reward={baseline['avg_reward']:.1f}"
    )
    print(f"  path efficiency           : {comparison['path_efficiency']:.1%} of optimal")
    if not args.no_render:
        print(f"  demos saved to            : {Path(args.output_dir) / 'demos'}")
        print(f"  plots saved to            : {Path(args.output_dir) / 'plots'}")


if __name__ == "__main__":
    main()
