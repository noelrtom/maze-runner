# Maze Runner — Learning to Navigate with Q-Learning

A tabular reinforcement-learning agent that learns to escape an 11×11 maze
without being told the route. The agent starts in the top-left corner, must
avoid walls, and learns through trial and error to reach the target in the
bottom-right corner.

The project includes:

- a self-contained maze environment with walls, start, target and configurable rewards
- tabular Q-Learning with epsilon-greedy exploration
- training metrics, saved Q-table and Matplotlib learning curves
- before/after animated GIFs plus an optional interactive Pygame viewer
- a reproducible hyperparameter / reward-shaping experiment sweep
- a technical report in [`REPORT.md`](REPORT.md)

## Results at a glance

| Metric | Result |
|---|---:|
| BFS shortest path | **26 steps** |
| Trained greedy policy | **26 steps** (100% of optimal) |
| Random policy success rate | **0.7%** over 300 episodes |
| Random policy average steps | 199.5 / 200 (truncated) |
| First successful training episode | 14 |
| Episode where 50-episode success reached 90% | 85 |
| Final 50-episode success rate | **100%** |
| Final 50-episode average reward | 69.8 |

Training defaults: 2,000 episodes, α = 0.1, γ = 0.95, ε decays from 1.0 to
0.05, step reward = −1, wall bump = −5, goal = +100.

## Demonstration: before vs. after training

| Before training (random policy) | After training (greedy policy) |
|---|---|
| ![Random agent wandering](results/demos/before_training.gif) | ![Trained agent solving the maze](results/demos/after_training.gif) |

The random agent walks into walls and runs out of the 90-step demo budget.
The trained agent follows the 26-step shortest path.

![Before and after paths](results/plots/before_after_paths.png)

## Learning curves

| Episode reward | Steps per episode | Success rate |
|---|---|---|
| ![Reward curve](results/plots/reward_curve.png) | ![Steps curve](results/plots/steps_per_episode.png) | ![Success rate](results/plots/success_rate.png) |

The reward curve rises sharply after roughly 50–150 episodes, and the
50-episode average settles near the return of the optimal policy.

![Learned state values and greedy path](results/plots/trained_path.png)

## Setup

Tested on Python **3.14.10** (Linux). Python 3.11+ should work.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Dependencies: `numpy`, `matplotlib`, `pillow` and `pygame-ce`. `pygame-ce` is
the maintained community edition and is imported as `pygame`; it is used for
the GIF renderer and optional live playback.

## Running the project

All commands are run from the repository root.

### 1. Train the agent

```bash
python -m src.train
```

This writes:

- `results/models/q_table.npy`
- `results/models/training_config.json`
- `results/metrics/training_metrics.json` and `.csv`
- `results/plots/reward_curve.png`
- `results/plots/steps_per_episode.png`
- `results/plots/success_rate.png`

Useful options:

```bash
python -m src.train --episodes 500 --alpha 0.2 --gamma 0.9 --seed 7
python -m src.train --reward-scheme sparse
python -m src.train --no-plots
```

### 2. Evaluate and render the demo

```bash
python -m src.evaluate
```

This runs the greedy policy, compares it with a random baseline, and writes:

- `results/models/evaluation.json`
- `results/demos/before_training.gif`
- `results/demos/after_training.gif`
- `results/plots/trained_path.png`
- `results/plots/before_after_paths.png`

Add `--interactive` to replay the trained route in a Pygame window:

```bash
python -m src.evaluate --interactive
```

Use `--no-render` for a text-only evaluation, or `--random-episodes 1000` to
make the baseline estimate more precise.

### 3. Re-run the experiments

```bash
python -m src.experiments --episodes 200 --seeds 42 7 123
```

This writes `results/experiments/hyperparameter_results.csv`,
`results/experiments/hyperparameter_summary.json`,
`results/plots/hyperparameter_comparison.png` and
`results/plots/experiment_success_curves.png`.

The experiment budget is deliberately smaller (200 episodes) than the final
training run (2,000) so that differences between configurations are visible.
See [`REPORT.md`](REPORT.md) for the analysis.

### 4. Run the tests

```bash
python -m unittest discover -s tests -v
```

### 5. Open the notebooks

If Jupyter is not installed, add it to the environment with `pip install jupyter`.

```bash
# Guided end-to-end walkthrough of the whole project
jupyter notebook notebooks/full_project_flow.ipynb

# Interactive tuning scratchpad
jupyter notebook notebooks/experiments.ipynb
```

`full_project_flow.ipynb` walks through configuration, the environment, a
manual Bellman update, the training loop, saved artifacts, evaluation,
visualization and the experiment sweep. The experiment notebook uses the same
environment, agent and training function as the CLI scripts.

## How it works

### Environment

- Grid maze loaded from `MAZE_LAYOUT` in `config.py` (`#` wall, `S` start,
  `T` target, `.` floor)
- State: `(row, col)`
- Actions: up, down, left, right
- Blocked moves leave the agent in place and incur a wall penalty
- Reaching the target ends the episode
- Rewards are configurable; the default scheme is:

| Event | Reward |
|---|---:|
| Each step | −1 |
| Bump into a wall | −5 (in addition to the step cost) |
| Reach target | +100 |

### Q-Learning update

The agent stores one value per `(row, col, action)` in a NumPy array and applies
the standard Bellman update after every transition:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \left[ r + \gamma \max_{a'} Q(s',a') - Q(s,a) \right]
$$

For terminal goal states the bootstrap term is omitted. Exploration uses an
epsilon-greedy policy; epsilon is multiplied by 0.995 after each episode until
it reaches 0.05. Ties among equal Q-values are broken randomly during training,
which prevents an all-zero table from repeatedly selecting the same action.

### Reward schemes

| Scheme | Step | Wall | Goal | Distance shaping |
|---|---:|---:|---:|---:|
| `step` (default) | −1.0 | −5.0 | +100.0 | 0.0 |
| `sparse` | 0.0 | −1.0 | +10.0 | 0.0 |
| `shaped` | −0.1 | −1.0 | +10.0 | 0.5 |

The shaped scheme adds a potential-based bonus for moving closer to the target,
`0.5 × (old_distance − new_distance)`, which preserves the optimal policy while
giving the agent a denser learning signal.

## Experiment summary

All experiments use 200 training episodes and three seeds (42, 7, 123).

| Configuration | Final success | Greedy success | Greedy steps | Avg reward (last 50) |
|---|---:|---:|---:|---:|
| baseline (α=0.1, γ=0.95, decay=0.995) | 100.0% | 3/3 | 26.0 | 10.2 |
| α=0.03 | 100.0% | **0/3** | **200.0** | −51.6 |
| α=0.30 | 100.0% | 3/3 | 26.0 | 6.7 |
| γ=0.80 | 100.0% | 3/3 | 26.0 | 12.1 |
| γ=0.99 | 100.0% | 3/3 | 26.0 | 8.2 |
| ε decay=0.990 | 100.0% | 3/3 | 26.0 | **55.6** |
| ε decay=0.998 | 100.0% | 3/3 | 26.0 | −135.0 |
| sparse reward | 54.7% | **1/3** | **142.0** | −19.6 |
| shaped reward | 100.0% | 3/3 | 26.0 | 4.7 |

Key observations:

- A very small learning rate (α=0.03) learns too slowly within 200 episodes;
  its final training success is 100% because epsilon still explores, but the
  greedy policy is poor.
- Fast epsilon decay (0.990) reaches high exploitation rewards sooner.
- Slow epsilon decay (0.998) keeps exploring and is still noisy at the end.
- The fully sparse reward is much less sample-efficient in this maze.
- Potential-based shaping matches the baseline while providing a denser signal.

![Hyperparameter comparison](results/plots/hyperparameter_comparison.png)

The full discussion, including limitations, is in [`REPORT.md`](REPORT.md).

## Project structure

```text
maze-runner/
├── README.md
├── REPORT.md
├── requirements.txt
├── config.py                  # Maze layout, rewards, hyperparameters, paths
├── src/
│   ├── environment.py         # Maze, collision handling, rewards, BFS
│   ├── agent.py               # Q-table, epsilon-greedy, Bellman update
│   ├── train.py               # Training loop, metrics, model saving
│   ├── evaluate.py            # Greedy/random evaluation, demo generation
│   └── experiments.py         # Hyperparameter and reward-scheme sweep
├── visualization/
│   ├── plotter.py             # Matplotlib learning curves and maze plots
│   └── renderer.py            # Pygame GIF renderer and interactive viewer
├── tests/                     # Environment and agent unit tests
├── notebooks/
│   ├── full_project_flow.ipynb  # Guided end-to-end code walkthrough
│   └── experiments.ipynb        # Interactive tuning scratchpad
└── results/                     # Generated models, plots, demos and metrics
```

## Reproducibility

- All random generators are seeded (`--seed`, default 42).
- The maze is deterministic and validated with BFS at startup.
- `training_config.json` stores the exact reward scheme and hyperparameters
  next to the Q-table, so evaluation rebuilds the same environment.
- The generated artifacts in `results/` are committed with the source so the
  README and report render immediately after cloning.

## Limitations

- Tabular Q-Learning scales poorly to large grids; the Q-table grows with
  `rows × cols × actions`.
- The agent is trained from one fixed start state, so it does not necessarily
  learn a globally optimal policy for every reachable cell.
- The environment is deterministic and fully observable.
- The maze is hand-crafted rather than procedurally generated.
- The random baseline has a small nonzero success rate because a long random
  walk can occasionally stumble onto the target.

## Future work

- DQN or function approximation for larger mazes
- random start positions and procedural maze generation
- stochastic transitions and noisy sensors
- comparison with SARSA, expected SARSA and Monte Carlo control
- reward-learning experiments and curriculum learning
