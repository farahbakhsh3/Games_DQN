import unittest

import numpy as np

from runner.action import Action
from runner.env import RunnerEnv
from runner.env_config import EnvConfig
from runner.observation import ObservationBuilder
from runner.reward import RewardConfig
from tests.fakes import ObservationBot, play_with_bot

# Fingerprints produced by the ORIGINAL single-file implementation (runner_env.py) when the
# observation bot played these games. The refactored code must reproduce them exactly.
GOLDEN = {
    (0, 1): {'steps': 2677, 'score': 857, 'reward': '317.5800000000036', 'terminated': True, 'digest': '43d844499a1b1cb5528793c2121427d3c1079c01'},
    (1, 3): {'steps': 258, 'score': 203, 'reward': '84.01999999999963', 'terminated': True, 'digest': '85109c6c0eccb8361e96198a53fda32d1e3a9dcc'},
    (2, 2): {'steps': 940, 'score': 557, 'reward': '217.23999999999694', 'terminated': True, 'digest': '4e9f0326ee91fdf506485272aa68cd9dd946ae1f'},
    (3, 4): {'steps': 2855, 'score': 5284, 'reward': '1437.340000000046', 'terminated': True, 'digest': '487ff06628e668551816b6c84d3e9de27f3f3303'},
}


class GoldenBehaviourTest(unittest.TestCase):
    def test_matches_the_original_implementation(self):
        for (seed, frame_skip), expected in GOLDEN.items():
            with self.subTest(seed=seed, frame_skip=frame_skip):
                env = RunnerEnv(EnvConfig(frame_skip=frame_skip), seed=seed)
                self.assertEqual(play_with_bot(env, seed, 6000), expected)


class RunnerEnvTest(unittest.TestCase):
    def test_spaces(self):
        self.assertEqual(RunnerEnv.n_actions, 3)
        self.assertEqual(RunnerEnv.obs_dim, 15)
        self.assertEqual([a.name for a in Action], ["RUN", "JUMP", "DUCK"])

    def test_observation_shape_dtype_and_range(self):
        env = RunnerEnv(seed=0)
        obs = env.reset()
        self.assertEqual(obs.shape, (ObservationBuilder.SIZE,))
        self.assertEqual(obs.dtype, np.float32)
        bot = ObservationBot(0.05, 0)
        for _ in range(600):
            obs, _, term, trunc, _ = env.step(bot.act(obs))
            # vertical speed / 10.5 reaches ~1.57 while fast-falling, so the bound is 2.0
            self.assertTrue(np.all(obs >= -2.0) and np.all(obs <= 2.0), obs)
            if term or trunc:
                obs = env.reset()

    def test_reset_with_seed_repeats_the_game(self):
        env = RunnerEnv(seed=1)

        def play():
            obs, total = env.reset(seed=42), 0.0
            for _ in range(300):
                obs, r, term, _, _ = env.step(0)
                total += r
                if term:
                    break
            return total, env.steps

        self.assertEqual(play(), play())

    def test_step_returns_the_gym_five_tuple(self):
        env = RunnerEnv(seed=0)
        env.reset()
        result = env.step(Action.RUN)
        self.assertEqual(len(result), 5)
        obs, reward, terminated, truncated, info = result
        self.assertIsInstance(reward, float)
        self.assertFalse(terminated or truncated)
        self.assertEqual(info, {"score": 0})

    def test_alive_reward_scales_with_frame_skip(self):
        cfg = EnvConfig(frame_skip=4, rewards=RewardConfig(alive_reward=0.5, pass_reward=0,
                                                           death_penalty=0, jump_penalty=0))
        env = RunnerEnv(cfg, seed=0)
        env.reset()
        self.assertAlmostEqual(env.step(Action.RUN)[1], 2.0)

    def test_jump_costs_a_penalty_only_when_a_jump_starts(self):
        cfg = EnvConfig(frame_skip=1, rewards=RewardConfig(alive_reward=0, pass_reward=0,
                                                           death_penalty=0, jump_penalty=0.25))
        env = RunnerEnv(cfg, seed=0)
        env.reset()
        self.assertAlmostEqual(env.step(Action.JUMP)[1], -0.25)
        self.assertAlmostEqual(env.step(Action.JUMP)[1], 0.0)       # already in the air

    def test_crash_terminates_with_the_death_penalty(self):
        cfg = EnvConfig(frame_skip=3, rewards=RewardConfig(alive_reward=0.1, pass_reward=1.0,
                                                           death_penalty=5.0, jump_penalty=0.02))
        env = RunnerEnv(cfg, seed=0)
        env.reset()
        for _ in range(2000):
            _, reward, terminated, truncated, _ = env.step(Action.RUN)
            if terminated:
                self.assertLess(reward, 0)
                self.assertFalse(truncated)
                return
        self.fail("standing still never crashed")

    def test_truncation_at_max_steps(self):
        env = RunnerEnv(EnvConfig(frame_skip=1), max_steps=5, seed=0)
        env.reset()
        flags = [env.step(Action.RUN)[2:4] for _ in range(5)]
        self.assertEqual(flags[:4], [(False, False)] * 4)
        self.assertEqual(flags[4], (False, True))

    def test_on_frame_callback_fires_once_per_game_frame(self):
        env = RunnerEnv(EnvConfig(frame_skip=3), seed=0)
        env.reset()
        calls = []
        env.step(Action.RUN, on_frame=calls.append)
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(c is env for c in calls))

    def test_env_config_round_trips_and_reads_the_legacy_layout(self):
        cfg = EnvConfig(2, RewardConfig(0.2, 2.0, 7.0, 0.1))
        self.assertEqual(EnvConfig.from_dict(cfg.to_dict()), cfg)
        legacy = {"frame_skip": 2, "alive_reward": 0.2, "pass_reward": 2.0,
                  "death_penalty": 7.0, "jump_penalty": 0.1}
        self.assertEqual(EnvConfig.from_dict(legacy), cfg)


if __name__ == "__main__":
    unittest.main()
