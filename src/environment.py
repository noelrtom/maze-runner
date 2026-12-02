"""Grid-world maze environment for the Q-Learning agent.

The environment is deliberately small and dependency-free (apart from NumPy
for convenient table handling).  It exposes a small Gym-style API:

    state = env.reset()
    next_state, reward, done, info = env.step(action)
"""

from __future__ import annotations

from collections import deque
from typing import Iterable, Mapping, Sequence

from config import (
    ACTION_DELTAS,
    ACTION_NAMES,
    DEFAULT_REWARD_SCHEME,
    MAZE_LAYOUT,
    N_ACTIONS,
    REWARD_SCHEMES,
    START,
    TARGET,
    WALL,
)


class MazeEnv:
    """A deterministic grid maze with start, target and obstacles."""

    def __init__(
        self,
        layout: Sequence[str] | None = None,
        rewards: Mapping[str, float] | None = None,
        reward_scheme_name: str = DEFAULT_REWARD_SCHEME,
    ) -> None:
        self.layout = tuple(layout or MAZE_LAYOUT)
        self._validate_layout()

        self.rows = len(self.layout)
        self.cols = len(self.layout[0])
        self.walls: set[tuple[int, int]] = set()
        self.start: tuple[int, int] = (0, 0)
        self.target: tuple[int, int] = (0, 0)
        self._find_special_cells()

        self.reward_scheme_name = reward_scheme_name
        scheme = dict(rewards if rewards is not None else REWARD_SCHEMES[reward_scheme_name])
        self.step_reward = float(scheme["step"])
        self.wall_penalty = float(scheme["wall"])
        self.goal_reward = float(scheme["goal"])
        self.distance_shaping = float(scheme.get("distance_shaping", 0.0))

        self.state = self.start
        self.steps = 0
        self.done = False

        # Fail fast if the maze is unsolvable.
        self.optimal_path = self.shortest_path()
        self.optimal_steps = len(self.optimal_path) - 1

    # ------------------------------------------------------------------
    # Construction / validation
    # ------------------------------------------------------------------
    def _validate_layout(self) -> None:
        if not self.layout:
            raise ValueError("Maze layout must not be empty.")
        width = len(self.layout[0])
        if width == 0 or any(len(row) != width for row in self.layout):
            raise ValueError("Every maze row must have the same non-zero length.")
        joined = "".join(self.layout)
        if joined.count(START) != 1:
            raise ValueError(f"Maze must contain exactly one start ({START}).")
        if joined.count(TARGET) != 1:
            raise ValueError(f"Maze must contain exactly one target ({TARGET}).")

    def _find_special_cells(self) -> None:
        for row, line in enumerate(self.layout):
            for col, cell in enumerate(line):
                if cell == WALL:
                    self.walls.add((row, col))
                elif cell == START:
                    self.start = (row, col)
                elif cell == TARGET:
                    self.target = (row, col)
        self.state = self.start

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------
    @property
    def shape(self) -> tuple[int, int]:
        return self.rows, self.cols

    @property
    def n_actions(self) -> int:
        return N_ACTIONS

    def is_walkable(self, state: tuple[int, int]) -> bool:
        row, col = state
        return (
            0 <= row < self.rows
            and 0 <= col < self.cols
            and (row, col) not in self.walls
        )

    def reset(self) -> tuple[int, int]:
        self.state = self.start
        self.steps = 0
        self.done = False
        return self.state

    def step(
        self, action: int
    ) -> tuple[tuple[int, int], float, bool, dict[str, object]]:
        if self.done:
            raise RuntimeError("step() called after the episode finished; call reset().")
        if not 0 <= action < N_ACTIONS:
            raise ValueError(f"Invalid action {action}; expected 0..{N_ACTIONS - 1}.")

        old_state = self.state
        dr, dc = ACTION_DELTAS[action]
        candidate = (old_state[0] + dr, old_state[1] + dc)
        hit_wall = not self.is_walkable(candidate)
        next_state = old_state if hit_wall else candidate

        self.steps += 1
        reward = self.step_reward
        if hit_wall:
            reward += self.wall_penalty

        old_distance = self.manhattan_distance(old_state, self.target)
        new_distance = self.manhattan_distance(next_state, self.target)
        if self.distance_shaping:
            # Potential-based shaping: phi(s) = -distance(s, target).
            reward += self.distance_shaping * (old_distance - new_distance)

        reached_target = next_state == self.target
        if reached_target:
            reward += self.goal_reward
            self.done = True

        self.state = next_state
        info = {
            "action": action,
            "action_name": ACTION_NAMES[action],
            "hit_wall": hit_wall,
            "distance_to_target": new_distance,
            "steps": self.steps,
        }
        return next_state, float(reward), self.done, info

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def manhattan_distance(a: tuple[int, int], b: tuple[int, int]) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def valid_actions(self, state: tuple[int, int] | None = None) -> list[int]:
        state = state or self.state
        valid = []
        for action, (dr, dc) in enumerate(ACTION_DELTAS):
            if self.is_walkable((state[0] + dr, state[1] + dc)):
                valid.append(action)
        return valid

    def walkable_states(self) -> list[tuple[int, int]]:
        return [
            (row, col)
            for row in range(self.rows)
            for col in range(self.cols)
            if (row, col) not in self.walls
        ]

    def shortest_path(
        self,
        start: tuple[int, int] | None = None,
        target: tuple[int, int] | None = None,
    ) -> list[tuple[int, int]]:
        """Breadth-first search returning the shortest path, inclusive."""
        start = start or self.start
        target = target or self.target
        if not self.is_walkable(start) or not self.is_walkable(target):
            raise ValueError("Start and target must be walkable cells.")

        queue: deque[tuple[int, int]] = deque([start])
        came_from: dict[tuple[int, int], tuple[int, int] | None] = {start: None}

        while queue:
            current = queue.popleft()
            if current == target:
                break
            for dr, dc in ACTION_DELTAS:
                neighbour = (current[0] + dr, current[1] + dc)
                if self.is_walkable(neighbour) and neighbour not in came_from:
                    came_from[neighbour] = current
                    queue.append(neighbour)

        if target not in came_from:
            raise ValueError("No path exists between the start and the target.")

        path = []
        node: tuple[int, int] | None = target
        while node is not None:
            path.append(node)
            node = came_from[node]
        path.reverse()
        return path

    def path_to_actions(self, path: Iterable[tuple[int, int]]) -> list[int]:
        """Convert a state path into a list of action indices."""
        points = list(path)
        actions = []
        for (r1, c1), (r2, c2) in zip(points, points[1:]):
            delta = (r2 - r1, c2 - c1)
            actions.append(ACTION_DELTAS.index(delta))
        return actions

    def ascii(self) -> str:
        """Return a printable view of the maze with the agent marked as A."""
        lines = []
        for row, line in enumerate(self.layout):
            chars = list(line)
            if row == self.state[0] and chars[self.state[1]] not in (WALL, TARGET):
                chars[self.state[1]] = "A"
            lines.append("".join(chars))
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"MazeEnv(shape={self.shape}, start={self.start}, target={self.target}, "
            f"optimal_steps={self.optimal_steps}, reward_scheme={self.reward_scheme_name!r})"
        )
