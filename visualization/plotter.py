"""Matplotlib plots for learning curves, paths and experiments."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from config import ROLLING_WINDOW, WALL  # noqa: E402

COLORS = {
    "wall": "#1e293b",
    "floor": "#f8fafc",
    "grid": "#cbd5e1",
    "start": "#22c55e",
    "target": "#f59e0b",
    "agent": "#ef4444",
    "trail": "#2563eb",
    "trail_before": "#ef4444",
    "accent": "#0ea5e9",
    "ink": "#0f172a",
    "muted": "#64748b",
}


def _rolling(values: Sequence[float], window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return arr
    window = max(1, min(window, len(arr)))
    smoothed = np.convolve(arr, np.ones(window) / window, mode="valid")
    return np.concatenate([np.full(window - 1, np.nan), smoothed])


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#94a3b8",
            "axes.labelcolor": COLORS["ink"],
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.color": COLORS["muted"],
            "ytick.color": COLORS["muted"],
            "font.size": 10,
            "legend.frameon": False,
            "figure.dpi": 120,
        }
    )


def _save(fig: plt.Figure, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_reward_curve(
    metrics: dict[str, Any], output_path: str | Path, window: int = ROLLING_WINDOW
) -> None:
    _style()
    rewards = np.asarray(metrics["rewards"], dtype=float)
    episodes = np.arange(1, len(rewards) + 1)
    smooth = _rolling(rewards, window)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(episodes, rewards, color=COLORS["accent"], alpha=0.22, linewidth=0.9, label="Episode reward")
    ax.plot(episodes, smooth, color=COLORS["accent"], linewidth=2.2, label=f"{window}-episode average")
    ax.set_title("Episode reward during training")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total reward")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right")
    _save(fig, output_path)


def plot_steps_per_episode(
    metrics: dict[str, Any],
    output_path: str | Path,
    optimal_steps: int | None = None,
    window: int = ROLLING_WINDOW,
) -> None:
    _style()
    steps = np.asarray(metrics["steps"], dtype=float)
    episodes = np.arange(1, len(steps) + 1)
    smooth = _rolling(steps, window)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(episodes, steps, color=COLORS["muted"], alpha=0.25, linewidth=0.9, label="Steps per episode")
    ax.plot(episodes, smooth, color=COLORS["ink"], linewidth=2.2, label=f"{window}-episode average")
    if optimal_steps is not None:
        ax.axhline(
            optimal_steps,
            color=COLORS["start"],
            linestyle="--",
            linewidth=1.5,
            label=f"BFS optimal ({optimal_steps})",
        )
    ax.set_ylim(bottom=0)
    ax.set_title("Steps taken per episode")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Steps")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right")
    _save(fig, output_path)


def plot_success_rate(
    metrics: dict[str, Any], output_path: str | Path, window: int = ROLLING_WINDOW
) -> None:
    _style()
    successes = np.asarray(metrics["successes"], dtype=float)
    episodes = np.arange(1, len(successes) + 1)
    smooth = _rolling(successes, window) * 100.0

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(episodes, smooth, color=COLORS["start"], linewidth=2.3, label=f"{window}-episode success rate")
    ax.axhline(90, color=COLORS["muted"], linestyle=":", linewidth=1.2, label="90% target")
    ax.set_ylim(-3, 103)
    ax.set_title("Success rate during training")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Success rate (%)")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right")
    _save(fig, output_path)


def generate_training_plots(
    metrics: dict[str, Any],
    output_dir: str | Path,
    optimal_steps: int | None = None,
    window: int = ROLLING_WINDOW,
) -> None:
    output_dir = Path(output_dir)
    plot_reward_curve(metrics, output_dir / "reward_curve.png", window=window)
    plot_steps_per_episode(
        metrics,
        output_dir / "steps_per_episode.png",
        optimal_steps=optimal_steps,
        window=window,
    )
    plot_success_rate(metrics, output_dir / "success_rate.png", window=window)


# ---------------------------------------------------------------------------
# Maze / policy visualisations
# ---------------------------------------------------------------------------
def _draw_maze(ax: plt.Axes, env: Any, fill_floor: bool = True) -> None:
    for row, line in enumerate(env.layout):
        for col, cell in enumerate(line):
            if cell == WALL:
                ax.add_patch(
                    Rectangle(
                        (col - 0.5, row - 0.5),
                        1,
                        1,
                        facecolor=COLORS["wall"],
                        edgecolor=COLORS["wall"],
                    )
                )
            elif fill_floor:
                ax.add_patch(
                    Rectangle(
                        (col - 0.5, row - 0.5),
                        1,
                        1,
                        facecolor=COLORS["floor"],
                        edgecolor=COLORS["grid"],
                        linewidth=0.4,
                    )
                )
            else:
                # Keep the Q-value heat map visible; only draw the grid lines.
                ax.add_patch(
                    Rectangle(
                        (col - 0.5, row - 0.5),
                        1,
                        1,
                        fill=False,
                        edgecolor=COLORS["grid"],
                        linewidth=0.4,
                    )
                )
    ax.set_xlim(-0.5, env.cols - 0.5)
    ax.set_ylim(env.rows - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.scatter(
        [env.start[1]],
        [env.start[0]],
        s=90,
        color=COLORS["start"],
        edgecolor="white",
        linewidth=1.2,
        zorder=4,
    )
    ax.scatter(
        [env.target[1]],
        [env.target[0]],
        s=130,
        marker="*",
        color=COLORS["target"],
        edgecolor="white",
        linewidth=1.0,
        zorder=4,
    )


def _draw_path(ax: plt.Axes, states: Iterable[tuple[int, int]], color: str, label: str) -> None:
    points = np.asarray(list(states), dtype=float)
    if len(points) == 0:
        return
    ax.plot(
        points[:, 1],
        points[:, 0],
        color=color,
        linewidth=2.2,
        alpha=0.9,
        label=label,
        zorder=5,
    )
    ax.scatter(points[:, 1], points[:, 0], s=12, color=color, zorder=5)


def plot_q_values(
    env: Any,
    q_table: np.ndarray,
    path: Sequence[tuple[int, int]],
    output_path: str | Path,
) -> None:
    _style()
    values = np.max(q_table, axis=2).copy()
    for row, col in env.walls:
        values[row, col] = np.nan

    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    cmap = plt.cm.viridis.copy()
    cmap.set_bad(COLORS["wall"])
    image = ax.imshow(values, cmap=cmap, interpolation="nearest")
    _draw_maze(ax, env, fill_floor=False)
    _draw_path(ax, path, COLORS["agent"], "Greedy path")
    ax.set_title("Learned state values and greedy path")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    colorbar.set_label("max Q(s, a)")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.13), fontsize=8, frameon=False)
    _save(fig, output_path)


def plot_path_comparison(
    env: Any,
    before_states: Sequence[tuple[int, int]],
    after_states: Sequence[tuple[int, int]],
    output_path: str | Path,
) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, states, title, color in zip(
        axes,
        [before_states, after_states],
        ["Before training (random policy)", "After training (greedy policy)"],
        [COLORS["trail_before"], COLORS["trail"]],
    ):
        _draw_maze(ax, env)
        _draw_path(ax, states, color, title)
        ax.set_title(title)
    fig.suptitle("Agent paths: before vs. after training", fontweight="bold", y=0.98)
    _save(fig, output_path)


# ---------------------------------------------------------------------------
# Experiment comparison
# ---------------------------------------------------------------------------
def _read_experiment_csv(csv_path: str | Path) -> list[dict[str, str]]:
    with Path(csv_path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def plot_hyperparameter_comparison(
    csv_path: str | Path,
    output_path: str | Path,
    window: int = ROLLING_WINDOW,
) -> None:
    """Bar chart with mean ± std of final success and greedy path length."""
    _style()
    rows = _read_experiment_csv(csv_path)
    if not rows:
        return

    labels: list[str] = []
    groups: list[str] = []
    success: dict[str, list[float]] = {}
    steps: dict[str, list[float]] = {}
    for row in rows:
        label = row["label"]
        if label not in success:
            labels.append(label)
            groups.append(row.get("group", "config"))
            success[label] = []
            steps[label] = []
        success[label].append(float(row["final_success_rate"]) * 100.0)
        steps[label].append(float(row["greedy_steps"]))

    group_colors = {
        "baseline": "#0f172a",
        "alpha": "#0ea5e9",
        "gamma": "#8b5cf6",
        "epsilon": "#f59e0b",
        "reward": "#22c55e",
    }
    colors = [group_colors.get(group, COLORS["muted"]) for group in groups]

    mean_success = [np.mean(success[label]) for label in labels]
    std_success = [np.std(success[label]) for label in labels]
    mean_steps = [np.mean(steps[label]) for label in labels]
    std_steps = [np.std(steps[label]) for label in labels]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    positions = np.arange(len(labels))
    axes[0].bar(
        positions,
        mean_success,
        yerr=std_success,
        color=colors,
        capsize=3,
        alpha=0.9,
    )
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Success rate, last 50 episodes (%)")
    axes[0].set_title("Final training success by configuration")

    axes[1].bar(
        positions,
        mean_steps,
        yerr=std_steps,
        color=colors,
        capsize=3,
        alpha=0.9,
    )
    axes[1].set_ylabel("Greedy policy steps (200 = failed / truncated)")
    axes[1].set_title("Path length after training (lower is better)")
    optimal = next(
        (float(row["optimal_steps"]) for row in rows if row.get("optimal_steps")),
        None,
    )
    if optimal is not None:
        axes[1].axhline(
            optimal,
            color=COLORS["start"],
            linestyle="--",
            linewidth=1.4,
            label=f"BFS optimal ({int(optimal)})",
        )
        axes[1].legend(loc="upper right", fontsize=8)

    for ax in axes:
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.2)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=group_colors[group])
        for group in dict.fromkeys(groups)
        if group in group_colors
    ]
    legend_labels = [group for group in dict.fromkeys(groups) if group in group_colors]
    if handles:
        fig.legend(
            handles,
            legend_labels,
            loc="lower center",
            ncol=len(handles),
            frameon=False,
            bbox_to_anchor=(0.5, -0.02),
        )
    fig.suptitle("Hyperparameter and reward-shaping comparison", fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, output_path)


def plot_success_curve_for_experiments(
    runs: Sequence[dict[str, Any]], output_path: str | Path
) -> None:
    """Optional plot overlaying training success curves from several runs."""
    _style()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for run in runs:
        successes = run.get("successes")
        if not successes:
            continue
        smooth = _rolling(successes, ROLLING_WINDOW) * 100.0
        ax.plot(
            np.arange(1, len(smooth) + 1),
            smooth,
            linewidth=1.6,
            label=run.get("label", "run"),
        )
    ax.set_title("Success-rate curves across configurations")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(-3, 103)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=7, ncol=2)
    _save(fig, output_path)
