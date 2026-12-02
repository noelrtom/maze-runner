"""Run hyperparameter / reward-shaping experiments and save a comparison.

Run from the repository root:

    python -m src.experiments
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (  # noqa: E402
    ALPHA,
    DEFAULT_REWARD_SCHEME,
    EPSILON_DECAY,
    GAMMA,
    MAX_STEPS,
    ROLLING_WINDOW,
    RESULTS_DIR,
    SEED,
)
from src.evaluate import greedy_rollout  # noqa: E402
from src.train import train_agent  # noqa: E402


def experiment_matrix() -> list[dict[str, Any]]:
    baseline = {
        "group": "baseline",
        "label": "baseline",
        "alpha": ALPHA,
        "gamma": GAMMA,
        "epsilon_decay": EPSILON_DECAY,
        "reward_scheme": DEFAULT_REWARD_SCHEME,
    }
    return [
        baseline,
        {**baseline, "group": "alpha", "label": "alpha=0.03", "alpha": 0.03},
        {**baseline, "group": "alpha", "label": "alpha=0.30", "alpha": 0.30},
        {**baseline, "group": "gamma", "label": "gamma=0.80", "gamma": 0.80},
        {**baseline, "group": "gamma", "label": "gamma=0.99", "gamma": 0.99},
        {
            **baseline,
            "group": "epsilon",
            "label": "epsilon decay=0.990",
            "epsilon_decay": 0.990,
        },
        {
            **baseline,
            "group": "epsilon",
            "label": "epsilon decay=0.998",
            "epsilon_decay": 0.998,
        },
        {
            **baseline,
            "group": "reward",
            "label": "reward=sparse",
            "reward_scheme": "sparse",
        },
        {
            **baseline,
            "group": "reward",
            "label": "reward=shaped",
            "reward_scheme": "shaped",
        },
    ]


def run_experiments(
    episodes: int = 200,
    seeds: tuple[int, ...] = (SEED, 7, 123),
    max_steps: int = MAX_STEPS,
    output_dir: str | Path = RESULTS_DIR,
) -> list[dict[str, Any]]:
    output_dir = Path(output_dir)
    experiments_dir = output_dir / "experiments"
    experiments_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    rows_for_curves: list[dict[str, Any]] = []
    for config in experiment_matrix():
        for seed in seeds:
            print(f"Running {config['label']} seed={seed} ...", flush=True)
            env, agent, metrics = train_agent(
                episodes=episodes,
                max_steps=max_steps,
                alpha=float(config["alpha"]),
                gamma=float(config["gamma"]),
                epsilon_decay=float(config["epsilon_decay"]),
                reward_scheme=str(config["reward_scheme"]),
                seed=seed,
                progress=False,
            )
            greedy = greedy_rollout(env, agent, max_steps=max_steps)
            summary = metrics["summary"]
            row = {
                "group": config["group"],
                "label": config["label"],
                "seed": seed,
                "alpha": config["alpha"],
                "gamma": config["gamma"],
                "epsilon_decay": config["epsilon_decay"],
                "reward_scheme": config["reward_scheme"],
                "episodes": episodes,
                "final_success_rate": round(summary["success_rate_last_window"], 4),
                "avg_reward_last_window": round(summary["avg_reward_last_window"], 2),
                "avg_steps_last_window": round(summary["avg_steps_last_window"], 2),
                "greedy_success": int(greedy["success"]),
                "greedy_steps": greedy["steps"],
                "optimal_steps": env.optimal_steps,
                "first_success_episode": summary["first_success_episode"],
                "converged_episode": summary["converged_episode"],
            }
            rows.append(row)
            rows_for_curves.append(
                {
                    "label": f"{config['label']} (seed {seed})",
                    "successes": metrics["successes"],
                }
            )
            print(
                f"  final success={row['final_success_rate']:.1%} | "
                f"greedy success={bool(row['greedy_success'])} | "
                f"steps={row['greedy_steps']} ({env.optimal_steps} optimal)"
            )

    csv_path = experiments_dir / "hyperparameter_results.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary_path = experiments_dir / "hyperparameter_summary.json"
    summary_path.write_text(
        json.dumps({"episodes": episodes, "seeds": seeds, "runs": rows}, indent=2),
        encoding="utf-8",
    )

    from visualization.plotter import (
        plot_hyperparameter_comparison,
        plot_success_curve_for_experiments,
    )

    plots_dir = output_dir / "plots"
    plot_hyperparameter_comparison(
        csv_path,
        plots_dir / "hyperparameter_comparison.png",
        window=ROLLING_WINDOW,
    )
    plot_success_curve_for_experiments(
        rows_for_curves,
        plots_dir / "experiment_success_curves.png",
    )

    print(f"\nSaved experiment results to {csv_path}")
    print(f"Saved comparison plot to {plots_dir / 'hyperparameter_comparison.png'}")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run maze-runner experiments.")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[SEED, 7, 123])
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--output-dir", type=str, default=RESULTS_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_experiments(
        episodes=args.episodes,
        seeds=tuple(args.seeds),
        max_steps=args.max_steps,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
