import unittest

from config import MAZE_LAYOUT
from src.environment import MazeEnv


class MazeEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.env = MazeEnv()

    def test_start_and_target_exist(self):
        self.assertEqual(self.env.start, (1, 1))
        self.assertEqual(self.env.target, (9, 9))
        self.assertGreater(self.env.optimal_steps, 0)

    def test_shortest_path_is_valid(self):
        path = self.env.shortest_path()
        self.assertEqual(path[0], self.env.start)
        self.assertEqual(path[-1], self.env.target)
        self.assertEqual(len(path) - 1, self.env.optimal_steps)
        for first, second in zip(path, path[1:]):
            self.assertTrue(self.env.is_walkable(second))
            self.assertEqual(
                abs(first[0] - second[0]) + abs(first[1] - second[1]), 1
            )

    def test_wall_collision_keeps_agent_in_place(self):
        state = self.env.reset()
        next_state, reward, done, info = self.env.step(0)  # up into wall
        self.assertEqual(next_state, state)
        self.assertTrue(info["hit_wall"])
        self.assertFalse(done)
        self.assertEqual(reward, self.env.step_reward + self.env.wall_penalty)

    def test_following_optimal_path_reaches_target(self):
        self.env.reset()
        actions = self.env.path_to_actions(self.env.optimal_path)
        total_reward = 0.0
        done = False
        for action in actions:
            _, reward, done, _ = self.env.step(action)
            total_reward += reward
        self.assertTrue(done)
        self.assertEqual(self.env.state, self.env.target)
        self.assertEqual(self.env.steps, self.env.optimal_steps)
        self.assertAlmostEqual(
            total_reward,
            self.env.step_reward * self.env.optimal_steps + self.env.goal_reward,
        )

    def test_reset_restores_start(self):
        self.env.reset()
        self.env.step(3)
        self.assertEqual(self.env.reset(), self.env.start)
        self.assertEqual(self.env.steps, 0)
        self.assertFalse(self.env.done)

    def test_layout_is_rectangular(self):
        width = len(MAZE_LAYOUT[0])
        self.assertTrue(all(len(row) == width for row in MAZE_LAYOUT))


if __name__ == "__main__":
    unittest.main()
