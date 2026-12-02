# Technical Report — Maze Runner with Tabular Q-Learning

## Abstract

This report documents a tabular Q-Learning agent that learns to solve an
11×11 grid maze. The agent observes only its current cell, chooses among four
movement actions, and receives scalar rewards for moving, colliding with walls
and reaching the target. After 2,000 training episodes it follows the
BFS-optimal 26-step path in greedy evaluation, compared with a 0.7% success
rate for a random policy. The report explains the Markov decision
process, reward design, Q-Learning update, implementation, hyperparameters,
experiments and limitations.

## 1. Introduction

Reinforcement learning (RL) studies agents that improve behaviour through
interaction with an environment. Instead of being given labelled examples of
the correct action, the agent receives rewards and must discover which actions
lead to good long-run outcomes.

The maze is a classic RL problem because it has a clear objective, discrete
states and a natural trade-off between exploration (trying new routes) and
exploitation (reusing known good routes). This project uses **tabular
Q-Learning**, a model-free, off-policy value-based method. A table stores the
estimated value of every state-action pair and is updated after each transition.

## 2. Problem formulation

### 2.1 Markov decision process

The task is modelled as a finite Markov decision process (MDP)
$(\mathcal{S}, \mathcal{A}, P, R, \gamma)$:

- **State space** $\mathcal{S}$: all walkable cells $(row, col)$ in the grid.
- **Action space** $\mathcal{A}$: `{up, down, left, right}` (indices 0–3).
- **Transition function** $P(s' \mid s,a)$: deterministic. A valid move enters
  the adjacent cell; a move into a wall leaves the agent in the same cell.
- **Reward function** $R(s,a,s')$: defined by the selected reward scheme.
- **Discount factor** $\gamma$: controls how much future reward matters.

An episode starts at `S = (1, 1)` and ends when the agent reaches
`T = (9, 9)`, or when the training loop reaches the step limit (200 steps).

### 2.2 Maze

```text
###########
#S#...#...#
#.#.#.#.#.#
#.#.#.#...#
#...#.#.#.#
#...#...#.#
#########.#
#.#.....#.#
#.#.###.#.#
#.....#..T#
###########
```

`#` is a wall/obstacle, `.` is walkable floor, `S` is the start and `T` is the
target. The environment validates the layout at startup: every row must have
the same length, there must be exactly one start and one target, and a
breadth-first search (BFS) must find a path between them. The BFS optimum for
this layout is **26 steps**.

### 2.3 Why a step penalty?

With only a goal reward, many action sequences that eventually reach the goal
have equal value. A per-step penalty makes shorter paths strictly better, and a
larger wall penalty discourages repeatedly colliding with walls. The default
scheme is therefore:

| Event | Reward |
|---|---:|
| Normal step | −1 |
| Move into a wall | −5 (plus the −1 step cost) |
| Reach the target | +100 |

The goal reward is terminal: the environment returns `done=True`, and the
Q-Learning update does not bootstrap from a terminal state. The theoretical
return of the optimal path is therefore
$100 - 26 = 74$, which matches the greedy evaluation reward exactly.

## 3. Q-Learning

### 3.1 Action-value function

For policy $\pi$, the action-value function is

$$
Q^\pi(s,a) = \mathbb{E}_\pi \left[ \sum_{k=0}^{\infty} \gamma^k R_{t+k+1} \mid S_t=s, A_t=a \right].
$$

The optimal action-value function $Q^*(s,a)$ satisfies the Bellman
optimality equation:

$$
Q^*(s,a) = \mathbb{E}\left[ R_{t+1} + \gamma \max_{a'} Q^*(S_{t+1}, a') \mid S_t=s, A_t=a \right].
$$

### 3.2 Update rule

After observing transition $(s, a, r, s')$, the agent applies

$$
Q(s,a) \leftarrow Q(s,a) + \alpha
\left[ r + \gamma \max_{a'} Q(s',a') - Q(s,a) \right].
$$

The bracketed term is the **temporal-difference (TD) error**. For a terminal
goal transition, the target is simply $r$, because there is no future return
after the episode ends.

The implementation stores the table as a NumPy array of shape
`(rows, cols, 4)`, so lookup and updates are direct:

```python
current = self.q_table[state][action]
target = reward if done else reward + self.gamma * self.q_table[next_state].max()
self.q_table[state][action] = current + self.alpha * (target - current)
```

### 3.3 Exploration

Actions are selected with an epsilon-greedy policy:

$$
a_t =
\begin{cases}
\text{uniform random action} & \text{with probability } \epsilon,\\
\arg\max_a Q(s,a) & \text{otherwise.}
\end{cases}
$$

Epsilon starts at 1.0 (pure exploration), is multiplied by 0.995 after every
episode, and stops at 0.05. This gives roughly 600 episodes of meaningful
exploration before the policy becomes mostly greedy.

When several actions share the maximum Q-value, a random one is selected during
training. This is important at the beginning, when the whole table is zero:
without random tie-breaking the agent would repeatedly choose action 0 and fail
to explore. Evaluation uses a deterministic argmax so the reported path is
reproducible.

### 3.4 Algorithm

```text
initialise Q(s, a) = 0 for every state and action
for episode = 1 ... N:
    s = reset()
    repeat until done or step limit:
        a = epsilon_greedy(s)
        s', r, done = env.step(a)
        Q(s, a) += alpha * (r + gamma * max_a' Q(s', a') - Q(s, a))
        s = s'
    epsilon = max(epsilon_min, epsilon * epsilon_decay)
```

## 4. Implementation

### 4.1 Module map

| Module | Responsibility |
|---|---|
| `config.py` | Maze layout, rewards, hyperparameters, output paths |
| `src/environment.py` | Maze validation, movement, collisions, rewards, BFS |
| `src/agent.py` | Q-table, epsilon-greedy selection, Bellman update, persistence |
| `src/train.py` | Episode loop, metrics, Q-table/metrics/plot saving |
| `src/evaluate.py` | Greedy rollout, random baseline, GIF/plot generation |
| `src/experiments.py` | Sweep over α, γ, ε decay and reward schemes |
| `visualization/plotter.py` | Reward, steps, success, value and comparison plots |
| `visualization/renderer.py` | Headless Pygame GIF rendering and interactive playback |
| `tests/` | Environment and agent unit tests |

### 4.2 Environment details

- `reset()` returns the start state and resets the step counter.
- `step(action)` returns `(next_state, reward, done, info)`.
- `info` contains the action name, whether a wall was hit, the Manhattan
  distance to the target and the episode step count.
- `shortest_path()` is a BFS used for validation, optimal-step reporting and
  path-efficiency evaluation.
- The agent cannot leave the grid or enter a wall cell.
- The target cell is walkable and terminates the episode on entry.

### 4.3 Training and artefacts

The training loop records episode reward, steps, success, epsilon and absolute
TD error. It saves:

- `results/models/q_table.npy` — the learned Q-table
- `results/models/training_config.json` — exact reward scheme and hyperparameters
- `results/metrics/training_metrics.json` / `.csv` — per-episode metrics
- learning-curve plots under `results/plots/`

The evaluation script reads the saved configuration so the environment and
reward function are reconstructed exactly rather than relying on defaults.

### 4.4 Rendering

The Pygame renderer draws the walls, start, target, trail, current agent and a
HUD showing step count, episode reward and success. It uses the SDL dummy video
driver when producing GIFs, so no display is required:

```python
os.environ["SDL_VIDEODRIVER"] = "dummy"
```

Frames are converted to Pillow images and saved as animated GIFs. The optional
`--interactive` mode opens a real Pygame window and supports space to pause,
`R` to replay and `Q`/`Esc` to quit.

## 5. Hyperparameters

| Parameter | Value | Rationale |
|---|---:|---|
| Episodes | 2,000 | Enough for exploration plus stable exploitation; full run takes ~1.5 s |
| Max steps per episode | 200 | About 7.7× the optimal path, so the agent can recover from loops |
| α (learning rate) | 0.10 | Stable incremental updates without excessive oscillation |
| γ (discount) | 0.95 | Values future rewards while still preferring shorter paths |
| ε start | 1.00 | Full exploration at the start |
| ε minimum | 0.05 | Keeps a small amount of exploration and avoids brittle overfitting |
| ε decay | 0.995/episode | Reaches 0.05 around episode 600 |
| Step reward | −1 | Makes shorter paths strictly better |
| Wall penalty | −5 | Discourages repeated collisions |
| Goal reward | +100 | Strong terminal signal relative to path costs |
| Seed | 42 | Reproducible runs |

The reward scale is arbitrary up to the learning rate; the important ratios are
that the goal reward dominates the total step cost and that wall collisions are
clearly worse than ordinary moves.

## 6. Experiments

### 6.1 Methodology

Two sets of experiments were run:

1. **Final training run**: 2,000 episodes with the default configuration and
   seed 42. This produced the committed Q-table and demo GIFs.
2. **Controlled comparison**: 200 episodes, three seeds (42, 7, 123), for nine
   configurations. The smaller budget is intentional: with 2,000 episodes every
   reasonable configuration reaches the optimal path, so differences in sample
   efficiency are hidden. At 200 episodes, slow learning and sparse rewards
   still show measurable failures.

For each run we record the final 50-episode training success rate, average
reward, greedy path length, greedy success and the episode at which the
50-episode success first reached 90%.

### 6.2 Final training run

| Metric | Value |
|---|---:|
| Episodes | 2,000 |
| BFS optimal steps | 26 |
| First successful episode | 14 |
| 90% rolling success reached | Episode 85 |
| Final 50-episode success | 100% |
| Final 50-episode average reward | 69.8 |
| Final 50-episode average steps | 27.4 |
| Greedy evaluation steps | 26 |
| Greedy evaluation reward | 74.0 |
| Greedy success | Yes |
| Path efficiency vs. BFS | 100% |

![Reward curve](results/plots/reward_curve.png)

![Steps per episode](results/plots/steps_per_episode.png)

![Success rate](results/plots/success_rate.png)

The reward curve shows an initial exploration phase with large negative returns
(caused by the 200-step limit and wall penalties), a rapid improvement between
episodes ~50 and ~150, and then convergence to the optimal return. The steps
curve drops toward the BFS optimum, and the success rate reaches 100%.

### 6.3 Evaluation against the random baseline

The random policy was run for 300 episodes with a 200-step limit:

| Policy | Success | Average steps | Average reward |
|---|---:|---:|---:|
| Random (300 episodes) | 0.7% | 199.5 | −666.2 |
| Trained greedy (1 deterministic rollout) | Yes | 26.0 | +74.0 |

The random policy occasionally reaches the target by chance because the maze is
small and 200 steps is a long random walk, but it almost always exhausts the
budget. The trained policy follows the shortest path on every greedy run.

![Before and after paths](results/plots/before_after_paths.png)

| Before training | After training |
|---|---|
| ![Random policy](results/demos/before_training.gif) | ![Greedy policy](results/demos/after_training.gif) |

### 6.4 Hyperparameter and reward comparison

Results are means over three seeds. “Greedy success” counts how many seeds
produced a greedy policy that reached the target; “greedy steps” uses 200 as the
failure/truncation value.

| Configuration | Final success | Greedy success | Greedy steps | Avg reward (last 50) | 90% at episode |
|---|---:|---:|---:|---:|---:|
| Baseline | 100.0% | 3/3 | 26.0 | 10.2 | 85.7 |
| α = 0.03 | 100.0% | **0/3** | **200.0** | −51.6 | 126.0 |
| α = 0.30 | 100.0% | 3/3 | 26.0 | 6.7 | 78.7 |
| γ = 0.80 | 100.0% | 3/3 | 26.0 | 12.1 | 86.7 |
| γ = 0.99 | 100.0% | 3/3 | 26.0 | 8.2 | 84.3 |
| ε decay = 0.990 | 100.0% | 3/3 | 26.0 | **55.6** | 74.3 |
| ε decay = 0.998 | 100.0% | 3/3 | 26.0 | −135.0 | 150.7 |
| Sparse reward | **54.7%** | **1/3** | **142.0** | −19.6 | 183.0 |
| Shaped reward | 100.0% | 3/3 | 26.0 | 4.7 | 81.0 |

![Hyperparameter comparison](results/plots/hyperparameter_comparison.png)

#### Learning rate

A small α (0.03) updates the table too slowly. Its final *training* success is
high because the agent still takes 5% random actions and eventually stumbles
onto the goal, but the greedy policy is unreliable — all three seeds failed to
reach the target greedily. A large α (0.30) learns quickly and reaches the
optimal path, but its average reward is lower than the baseline, consistent with
noisier value estimates. α = 0.10 is the best balance in this experiment.

#### Discount factor

Both γ = 0.80 and γ = 0.99 reach the optimal path within 200 episodes. The step
penalty already provides a strong signal for short paths, so the maze is not
sensitive to moderate changes in γ. γ = 0.80 is slightly more myopic but still
sufficient; γ = 0.99 is a safer general-purpose choice for longer horizons.

#### Exploration schedule

Fast decay (0.990) reaches high exploitation reward quickly: the agent stops
exploring earlier and spends more episodes refining the greedy path. Its final
average reward is much higher than the baseline. Slow decay (0.998) still has a
noisy training curve after 200 episodes, although its greedy path eventually
reaches the target. This illustrates the exploration–exploitation trade-off:
decay too fast and the agent may miss better routes; decay too slowly and it
wastes samples on random moves.

#### Reward structure

The sparse scheme is clearly the least sample-efficient. With no step cost and
only a +10 goal signal, the agent receives almost no useful gradient until it
finds the target. Two of three seeds failed to produce a working greedy policy
within 200 episodes. The shaped scheme uses potential-based distance shaping:

$$
r'_t = r_t + \lambda \left( \phi(s_{t+1}) - \phi(s_t) \right),
\quad \phi(s) = -\text{ManhattanDistance}(s, \text{target}).
$$

Because the shaping term is a potential difference, the optimal policy is
unchanged. It supplies a dense “moving closer is good” signal and matches the
baseline's success while reducing the variance in early learning. The default
step-penalty scheme remains preferable for a clean, easy-to-explain reward
design with no shaping assumptions.

## 7. Observations

1. **The environment is learnable with a tiny table.** The Q-table has only
   $11 \times 11 \times 4 = 484$ values, and training takes about 1.5 seconds.
2. **Reward design matters more than γ in this maze.** The step penalty gives a
   strong ordering over paths; sparse rewards are much harder.
3. **Exploration noise can hide a bad greedy policy.** The α = 0.03 run reports
   ~100% final training success yet 0/3 greedy success. Evaluation with
   ε = 0 is essential; training success alone is not sufficient.
4. **Random tie-breaking is necessary early.** A zero-initialized table with a
   deterministic argmax always chooses the same action and can get stuck.
5. **The learned path is exactly BFS-optimal.** With step cost −1 and goal +100,
   the optimal return is 74, which the greedy evaluation reproduces.

## 8. Limitations

- **Tabular scaling.** The Q-table grows linearly with the number of cells and
  actions; a 100×100 maze would need 40,000 values per action layer and much
  more experience. Function approximation (DQN) would scale better.
- **Single start state.** Training always starts at `(1, 1)`. Values for cells
  not visited by the optimal trajectory may be poorly estimated, so the policy
  is not guaranteed to be optimal from arbitrary start positions.
- **Deterministic dynamics.** The environment has no slip, noise or moving
  obstacles. Real robots face stochastic transitions; SARSA or robust RL methods
  may be more appropriate there.
- **Hand-crafted maze.** The layout is fixed. Procedural generation would test
  generalization and prevent the agent from memorizing one map.
- **Small evaluation budget.** The random baseline uses 300 episodes; its 0.7%
  success rate is an estimate, not an exact probability.
- **Limited hyperparameter grid.** The sweep covers a small set of values and
  three seeds. Differences of a few percentage points should not be treated as
  definitive.
- **Shaping assumes a distance metric.** The Manhattan potential is sensible for
  this grid but would need redesign for other environments.

## 9. Conclusion

A tabular Q-Learning agent successfully learned to solve an 11×11 maze from
scratch. After 2,000 episodes it reached 100% training success and followed the
BFS-optimal 26-step path in greedy evaluation, compared with a 0.7% success rate
for a random policy. The experiment sweep showed that the learning rate and
reward structure have a larger effect on sample efficiency than moderate changes
to the discount factor, and that epsilon decay controls the
exploration–exploitation trade-off. The project demonstrates the core RL loop:
define an MDP, choose a reward that encodes the objective, interact repeatedly,
and evaluate the resulting policy separately from the noisy training metrics.

## 10. Reproducing the results

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m unittest discover -s tests -v
python -m src.train --episodes 2000 --seed 42
python -m src.evaluate --random-episodes 300
python -m src.experiments --episodes 200 --seeds 42 7 123
```

The committed `results/` directory contains the outputs of these commands.

## 11. References

1. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An
   Introduction* (2nd ed.). MIT Press. Chapters 3 and 6.
2. Watkins, C. J. C. H., & Dayan, P. (1992). Q-Learning. *Machine Learning*,
   8, 279–292.
3. Ng, A. Y., Harada, D., & Russell, S. (1999). Policy invariance under reward
   transformations: Theory and application to reward shaping. *ICML*.
4. Pygame Community Edition documentation: <https://pyga.me/>
5. Matplotlib documentation: <https://matplotlib.org/>
