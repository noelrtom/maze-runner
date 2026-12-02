"""Central configuration for the Maze Runner Q-Learning project.

Every tuneable value lives here so experiments can override it in one place.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Maze
# ---------------------------------------------------------------------------
# S = start, T = target, # = wall / obstacle, . = walkable floor.
# The layout is validated at runtime (rectangular shape, exactly one S and T,
# and a path from start to target must exist).
MAZE_LAYOUT = [
    "###########",
    "#S#...#...#",
    "#.#.#.#.#.#",
    "#.#.#.#...#",
    "#...#.#.#.#",
    "#...#...#.#",
    "#########.#",
    "#.#.....#.#",
    "#.#.###.#.#",
    "#.....#..T#",
    "###########",
]

START_STATE = (1, 1)
TARGET_STATE = (9, 9)

# Cell symbols used by the environment, plots and renderer.
WALL = "#"
START = "S"
TARGET = "T"
FLOOR = "."

# 0 = up, 1 = down, 2 = left, 3 = right
ACTION_NAMES = ("up", "down", "left", "right")
ACTION_DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1))
N_ACTIONS = len(ACTION_NAMES)

# ---------------------------------------------------------------------------
# Reward schemes
# ---------------------------------------------------------------------------
# "step" is the default: every step costs something, bumping a wall costs more,
# and reaching the target gives a large terminal bonus.  "sparse" only rewards
# the goal.  "shaped" adds a potential-based distance bonus to speed up learning.
REWARD_SCHEMES = {
    "step": {
        "step": -1.0,
        "wall": -5.0,
        "goal": 100.0,
        "distance_shaping": 0.0,
    },
    "sparse": {
        "step": 0.0,
        "wall": -1.0,
        "goal": 10.0,
        "distance_shaping": 0.0,
    },
    "shaped": {
        "step": -0.1,
        "wall": -1.0,
        "goal": 10.0,
        "distance_shaping": 0.5,
    },
}
DEFAULT_REWARD_SCHEME = "step"

# ---------------------------------------------------------------------------
# Q-Learning hyperparameters
# ---------------------------------------------------------------------------
EPISODES = 2000
MAX_STEPS = 200
ALPHA = 0.1
GAMMA = 0.95
EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.995
SEED = 42
ROLLING_WINDOW = 50

# ---------------------------------------------------------------------------
# Output locations
# ---------------------------------------------------------------------------
RESULTS_DIR = "results"
MODEL_DIR = f"{RESULTS_DIR}/models"
METRICS_DIR = f"{RESULTS_DIR}/metrics"
PLOTS_DIR = f"{RESULTS_DIR}/plots"
DEMOS_DIR = f"{RESULTS_DIR}/demos"
EXPERIMENTS_DIR = f"{RESULTS_DIR}/experiments"

Q_TABLE_PATH = f"{MODEL_DIR}/q_table.npy"
TRAINING_METRICS_PATH = f"{METRICS_DIR}/training_metrics.json"
EVALUATION_PATH = f"{MODEL_DIR}/evaluation.json"
