import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.agent import QLearningAgent
from src.environment import MazeEnv


class QLearningAgentTests(unittest.TestCase):
    def setUp(self):
        self.env = MazeEnv()
        self.agent = QLearningAgent(
            self.env.rows,
            self.env.cols,
            alpha=0.5,
            gamma=0.9,
            epsilon_start=0.0,
            epsilon_min=0.0,
            seed=1,
        )

    def test_q_table_shape(self):
        self.assertEqual(
            self.agent.q_table.shape, (self.env.rows, self.env.cols, 4)
        )
        self.assertTrue(np.all(self.agent.q_table == 0))

    def test_bellman_update(self):
        state = (2, 2)
        next_state = (2, 3)
        self.agent.q_table[next_state] = [1.0, 2.0, 3.0, 4.0]
        td_error = self.agent.update(state, 1, 10.0, next_state, done=False)
        expected = 0.5 * (10.0 + 0.9 * 4.0)
        self.assertAlmostEqual(self.agent.q_table[state][1], expected)
        self.assertAlmostEqual(td_error, 10.0 + 0.9 * 4.0)

    def test_terminal_update_does_not_bootstrap(self):
        state = (2, 2)
        self.agent.q_table[(2, 3)] = [100.0, 100.0, 100.0, 100.0]
        self.agent.update(state, 0, 10.0, (2, 3), done=True)
        self.assertAlmostEqual(self.agent.q_table[state][0], 5.0)

    def test_greedy_choice_and_epsilon_decay(self):
        state = (2, 2)
        self.agent.q_table[state] = [0.0, 5.0, 1.0, -1.0]
        self.assertEqual(self.agent.choose_action(state), 1)
        self.agent.epsilon = 1.0
        self.agent.epsilon_min = 0.05
        self.agent.epsilon_decay = 0.5
        self.assertEqual(self.agent.decay_epsilon(), 0.5)
        self.assertEqual(self.agent.decay_epsilon(), 0.25)

    def test_save_and_load_roundtrip(self):
        self.agent.q_table[1, 1, 2] = 7.5
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "q.npy"
            self.agent.save(path)
            loaded = QLearningAgent.load(path, seed=2)
        np.testing.assert_allclose(loaded.q_table, self.agent.q_table)


if __name__ == "__main__":
    unittest.main()
