"""Integration checks for the training entry point and its physical rollouts."""

import unittest

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np

from remy_sim.gym_env import ENV_ID, RemyRacingEnv


class RacingTests(unittest.TestCase):
    def test_gymnasium_contract(self):
        with RemyRacingEnv(gate_count=1, spawn_jitter=0.03, gate_jitter=0.03) as env:
            check_env(env, skip_render_check=True)

    def test_one_gate_can_be_finished_under_motor_power(self):
        with gym.make(ENV_ID, gate_count=1, episode_steps=500) as env:
            obs, info = env.reset(seed=42)
            self.assertTrue(all(info["ground_contacts"].values()))
            self.assertEqual(obs[-1], 0.0)
            total_reward = 0.0
            for _ in range(500):
                obs, reward, terminated, truncated, info = env.step([0.5, 0.5])
                total_reward += reward
                self.assertLessEqual(np.max(np.abs(info["motor_torque_nm"])), 0.18)
                if terminated or truncated:
                    break
            self.assertTrue(terminated, info)
            self.assertFalse(truncated, info)
            self.assertTrue(info["is_success"], info)
            self.assertEqual(info["gates_passed"], 1)
            self.assertGreater(info["position_m"][0], 1.0)
            self.assertGreater(total_reward, 10.0)

    def test_post_collision_terminates_without_credit(self):
        with gym.make(ENV_ID, gate_count=1, spawn=(0.65, 0.305, 0.0)) as env:
            env.reset(seed=5)
            for _ in range(250):
                _, reward, terminated, truncated, info = env.step([0.5, 0.5])
                if terminated or truncated:
                    break
            self.assertTrue(terminated, info)
            self.assertEqual(info["outcome"], "collision")
            self.assertEqual(info["gates_passed"], 0)
            self.assertLess(reward, -19.0)

    def test_timeout_and_seeded_clients(self):
        options = dict(gate_count=1, episode_steps=4, spawn_jitter=0.04, gate_jitter=0.05)
        with gym.make(ENV_ID, **options) as first, gym.make(ENV_ID, **options) as second:
            np.testing.assert_array_equal(first.reset(seed=7)[0], second.reset(seed=7)[0])
            for action in ([0.5, -0.5], [0.25, 0.5], [0.5, 0.5], [0.0, 0.0]):
                a, b = first.step(action), second.step(action)
                np.testing.assert_array_equal(a[0], b[0])
                self.assertEqual(a[1:4], b[1:4])
            self.assertEqual(a[2:4], (False, True))
            self.assertEqual(a[4]["outcome"], "timeout")
            with self.assertRaises(gym.error.ResetNeeded):
                first.step([0.0, 0.0])

    def test_headless_rgb_frame(self):
        with gym.make(ENV_ID, render_mode="rgb_array") as env:
            env.reset(seed=0)
            frame = env.render()
            self.assertEqual(frame.shape, (480, 640, 3))
            self.assertEqual(frame.dtype, np.uint8)
            self.assertGreater(frame.std(), 0)
