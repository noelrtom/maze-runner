"""Train a Q-Learning agent on the maze and save metrics / model artifacts.

Run from the repository root:

    python -m src.train
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Allow `python src/train.py` as well as `python -m src.train`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (  # noqa: E402
    ALPHA,
    DEFAULT_REWARD_SCHEME,
    EPSILON_DECAY,
    EPSILON_MIN,
    EPSILON_START,
    EPISODES,
    GAMMA,
    MAZE_LAYOUT,
    MAX_STEPS,
    PLOTS_DIR,
    Q_TABLE_PATH,
    RESULTS_DIR,
    REWARD_SCHEMES,
    ROLLING_WINDOW,
    SEED,
    TRAINING_METRICS_PATH,
)
from src.agent import QLearningAgent  # noqa: E402
from src.environment import MazeEnv  # noqa: E402


def rolling_mean(values: list[float] | np.ndarray, window: int) -> np.ndarray:
    """Centered-ish trailing moving average that has the same length as input."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return arr
    window = max(1, min(window, len(arr)))
    kernel = np.ones(window, dtype=float) / window
    smoothed = np.convolve(arr, kernel, mode="valid")
    # Left-pad so index i is the mean of the last `window` values ending at i.
    return np.concatenate([np.full(window - 1, np.nan), smoothed])


def train_agent(
    episodes: int = EPISODES,
    max_steps: int = MAX_STEPS,
    alpha: float = ALPHA,
    gamma: float = GAMMA,
    epsilon_start: float = EPSILON_START,
    epsilon_min: float = EPSILON_MIN,
    epsilon_decay: float = EPSILON_DECAY,
    reward_scheme: str = DEFAULT_REWARD_SCHEME,
    seed: int = SEED,
    progress: bool = False,
) -> tuple[MazeEnv, QLearningAgent, dict[str, Any]]:
    """Train an agent and return the environment, agent and metrics."""
    if reward_scheme not in REWARD_SCHEMES:
        raise ValueError(
            f"Unknown reward scheme {reward_scheme!r}; choose from {sorted(REWARD_SCHEMES)}."
        )

    random.seed(seed)
    np.random.seed(seed)

    env = MazeEnv(
        layout=MAZE_LAYOUT,
        rewards=REWARD_SCHEMES[reward_scheme],
        reward_scheme_name=reward_scheme,
    )
    agent = QLearningAgent(
        env.rows,
        env.cols,
        n_actions=env.n_actions,
        alpha=alpha,
        gamma=gamma,
        epsilon_start=epsilon_start,
        epsilon_min=epsilon_min,
        epsilon_decay=epsilon_decay,
        seed=seed,
    )

    rewards: list[float] = []
    steps_per_episode: list[int] = []
    successes: list[int] = []
    epsilons: list[float] = []
    td_errors: list[float] = []

    started = time.perf_counter()
    for episode in range(1, episodes + 1):
        state = env.reset()
        total_reward = 0.0
        done = False
        steps = 0

        while not done and steps < max_steps:
            action = agent.choose_action(state)
            next_state, reward, done, _ = env.step(action)
            td_error = agent.update(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            steps += 1
            td_errors.append(abs(td_error))

        success = int(done and state == env.target)
        rewards.append(total_reward)
        steps_per_episode.append(steps)
        successes.append(success)
        epsilons.append(agent.epsilon)
        agent.decay_epsilon()

        if progress and (episode % 100 == 0 or episode == 1 or episode == episodes):
            recent_success = float(np.mean(successes[-ROLLING_WINDOW:]))
            recent_reward = float(np.mean(rewards[-ROLLING_WINDOW:]))
            print(
                f"episode {episode:4d}/{episodes} | "
                f"eps={epsilons[-1]:.3f} | "
                f"success(last {ROLLING_WINDOW})={recent_success:.2f} | "
                f"reward(last {ROLLING_WINDOW})={recent_reward:7.2f} | "
                f"steps={steps:3d}"
            )

    elapsed = time.perf_counter() - started
    success_rolling = rolling_mean(successes, ROLLING_WINDOW)
    reward_rolling = rolling_mean(rewards, ROLLING_WINDOW)
    steps_rolling = rolling_mean(steps_per_episode, ROLLING_WINDOW)

    first_success = next((i + 1 for i, value in enumerate(successes) if value), None)
    converged = None
    for i, value in enumerate(success_rolling):
        if not np.isnan(value) and value >= 0.9:
            converged = i + 1
            break

    metrics: dict[str, Any] = {
        "metadata": {
            "seed": seed,
            "episodes": episodes,
            "max_steps": max_steps,
            "alpha": alpha,
            "gamma": gamma,
            "epsilon_start": epsilon_start,
            "epsilon_min": epsilon_min,
            "epsilon_decay": epsilon_decay,
            "reward_scheme": reward_scheme,
            "rewards": dict(REWARD_SCHEMES[reward_scheme]),
            "maze_shape": [env.rows, env.cols],
            "start": list(env.start),
            "target": list(env.target),
            "optimal_steps": env.optimal_steps,
            "elapsed_seconds": round(elapsed, 3),
        },
        "rewards": rewards,
        "steps": steps_per_episode,
        "successes": successes,
        "epsilons": epsilons,
        "td_errors_abs": td_errors,
        "summary": {
            "success_rate_last_window": float(np.mean(successes[-ROLLING_WINDOW:])),
            "avg_reward_last_window": float(np.mean(rewards[-ROLLING_WINDOW:])),
            "avg_steps_last_window": float(np.mean(steps_per_episode[-ROLLING_WINDOW:])),
            "first_success_episode": first_success,
            "converged_episode": converged,
            "optimal_steps": env.optimal_steps,
            "elapsed_seconds": round(elapsed, 3),
        },
    }
    return env, agent, metrics


def save_training_artifacts(
    env: MazeEnv,
    agent: QLearningAgent,
    metrics: dict[str, Any],
    model_path: str | Path = Q_TABLE_PATH,
    metrics_path: str | Path = TRAINING_METRICS_PATH,
    plot_dir: str | Path = PLOTS_DIR,
    make_plots: bool = True,
) -> None:
    model_path = Path(model_path)
    metrics_path = Path(metrics_path)
    plot_dir = Path(plot_dir)

    agent.save(model_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Save a compact CSV as well, which is convenient for reports/notebooks.
    csv_path = metrics_path.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["episode", "reward", "steps", "success", "epsilon"])
        for episode, (reward, steps, success, epsilon) in enumerate(
            zip(
                metrics["rewards"],
                metrics["steps"],
                metrics["successes"],
                metrics["epsilons"],
            ),
            start=1,
        ):
            writer.writerow([episode, reward, steps, success, epsilon])

    # Save the exact configuration next to the model so evaluation can rebuild
    # the same environment and reward function.
    config_path = model_path.parent / "training_config.json"
    config_path.write_text(
        json.dumps(
            {
                "metadata": metrics["metadata"],
                "q_table_shape": list(agent.q_table.shape),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if make_plots:
        from visualization.plotter import generate_training_plots

        generate_training_plots(
            metrics,
            plot_dir,
            optimal_steps=env.optimal_steps,
            window=ROLLING_WINDOW,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Q-Learning maze runner.")
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument("--gamma", type=float, default=GAMMA)
    parser.add_argument("--epsilon-start", type=float, default=EPSILON_START)
    parser.add_argument("--epsilon-min", type=float, default=EPSILON_MIN)
    parser.add_argument("--epsilon-decay", type=float, default=EPSILON_DECAY)
    parser.add_argument(
        "--reward-scheme",
        choices=sorted(REWARD_SCHEMES),
        default=DEFAULT_REWARD_SCHEME,
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output-dir", type=str, default=RESULTS_DIR)
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    model_path = output_dir / "models" / "q_table.npy"
    metrics_path = output_dir / "metrics" / "training_metrics.json"
    plot_dir = output_dir / "plots"

    print("Training Q-Learning agent")
    print(
        f"  episodes={args.episodes} alpha={args.alpha} gamma={args.gamma} "
        f"epsilon={args.epsilon_start}->{args.epsilon_min} "
        f"decay={args.epsilon_decay} reward={args.reward_scheme} seed={args.seed}"
    )
    env, agent, metrics = train_agent(
        episodes=args.episodes,
        max_steps=args.max_steps,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon_start=args.epsilon_start,
        epsilon_min=args.epsilon_min,
        epsilon_decay=args.epsilon_decay,
        reward_scheme=args.reward_scheme,
        seed=args.seed,
        progress=True,
    )
    save_training_artifacts(
        env,
        agent,
        metrics,
        model_path=model_path,
        metrics_path=metrics_path,
        plot_dir=plot_dir,
        make_plots=not args.no_plots,
    )

    summary = metrics["summary"]
    print("\nTraining complete")
    print(f"  optimal path length : {env.optimal_steps} steps")
    print(f"  success rate (last {ROLLING_WINDOW} episodes): "
          f"{summary['success_rate_last_window']:.1%}")
    print(f"  avg reward (last {ROLLING_WINDOW})           : "
          f"{summary['avg_reward_last_window']:.2f}")
    print(f"  first success episode                      : "
          f"{summary['first_success_episode']}")
    print(f"  Q-table saved to                           : {model_path}")
    print(f"  metrics saved to                           : {metrics_path}")
    print(f"  plots saved to                             : {plot_dir}")


if __name__ == "__main__":
    main()
