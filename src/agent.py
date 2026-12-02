"""Tabular Q-Learning agent."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from config import (
    ALPHA,
    EPSILON_DECAY,
    EPSILON_MIN,
    EPSILON_START,
    GAMMA,
    N_ACTIONS,
    SEED,
)


class QLearningAgent:
    """Q-Learning with epsilon-greedy exploration.

    The Q-table is indexed as ``q_table[row, col, action]``.  Keeping it in
    NumPy makes saving, loading and plotting straightforward.
    """

    def __init__(
        self,
        n_rows: int,
        n_cols: int,
        n_actions: int = N_ACTIONS,
        alpha: float = ALPHA,
        gamma: float = GAMMA,
        epsilon_start: float = EPSILON_START,
        epsilon_min: float = EPSILON_MIN,
        epsilon_decay: float = EPSILON_DECAY,
        seed: int | None = SEED,
    ) -> None:
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1].")
        if not 0 <= gamma <= 1:
            raise ValueError("gamma must be in [0, 1].")
        if not 0 <= epsilon_min <= epsilon_start <= 1:
            raise ValueError("Expected 0 <= epsilon_min <= epsilon_start <= 1.")

        self.n_rows = n_rows
        self.n_cols = n_cols
        self.n_actions = n_actions
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon_start)
        self.epsilon_start = float(epsilon_start)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.rng = np.random.default_rng(seed)

        self.q_table = np.zeros((n_rows, n_cols, n_actions), dtype=np.float64)

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------
    def choose_action(self, state: tuple[int, int], explore: bool = True) -> int:
        """Epsilon-greedy action selection."""
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return self.greedy_action(state)

    def greedy_action(
        self, state: tuple[int, int], random_tie_break: bool = True
    ) -> int:
        """Return the highest-value action for ``state``.

        Ties are broken randomly during training/evaluation so an all-zero
        Q-table does not always choose the same action.  Set
        ``random_tie_break=False`` for a fully deterministic rollout.
        """
        values = self.q_table[state]
        best = np.flatnonzero(np.isclose(values, values.max()))
        if random_tie_break:
            return int(self.rng.choice(best))
        return int(best[0])

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------
    def update(
        self,
        state: tuple[int, int],
        action: int,
        reward: float,
        next_state: tuple[int, int],
        done: bool,
    ) -> float:
        """Apply one Q-Learning (Bellman) update and return the TD error."""
        current = self.q_table[state][action]
        if done:
            target = reward
        else:
            target = reward + self.gamma * float(np.max(self.q_table[next_state]))
        td_error = target - current
        self.q_table[state][action] = current + self.alpha * td_error
        return float(td_error)

    def decay_epsilon(self) -> float:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return self.epsilon

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.q_table)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        alpha: float = ALPHA,
        gamma: float = GAMMA,
        seed: int | None = SEED,
    ) -> "QLearningAgent":
        q_table = np.load(Path(path))
        if q_table.ndim != 3:
            raise ValueError(f"Expected a 3-D Q-table, got shape {q_table.shape}.")
        n_rows, n_cols, n_actions = q_table.shape
        agent = cls(
            n_rows,
            n_cols,
            n_actions=n_actions,
            alpha=alpha,
            gamma=gamma,
            epsilon_start=0.0,
            epsilon_min=0.0,
            epsilon_decay=1.0,
            seed=seed,
        )
        agent.q_table = q_table.astype(np.float64, copy=True)
        return agent

    # ------------------------------------------------------------------
    # Introspection helpers
    # ------------------------------------------------------------------
    def greedy_path(self, start: tuple[int, int], max_steps: int = 500) -> list[int]:
        """Return the actions chosen by the greedy policy, without an env.

        This is mainly useful for debugging; evaluation should step the real
        environment so wall collisions are handled correctly.
        """
        from config import ACTION_DELTAS

        state = start
        actions: list[int] = []
        for _ in range(max_steps):
            action = self.greedy_action(state, random_tie_break=False)
            actions.append(action)
            dr, dc = ACTION_DELTAS[action]
            state = (state[0] + dr, state[1] + dc)
        return actions

    def max_q_grid(self) -> np.ndarray:
        return np.max(self.q_table, axis=2)

    def state_values(self, states: Sequence[tuple[int, int]]) -> np.ndarray:
        return np.array([np.max(self.q_table[state]) for state in states])
