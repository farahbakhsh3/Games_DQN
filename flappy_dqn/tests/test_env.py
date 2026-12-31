import unittest

import numpy as np

from game import settings as S
from game.action import Action
from game.env import FlappyEnv
from game.env_config import EnvConfig
from game.pipe import Pipe
from game.reward import RewardConfig
from tests.fakes import ObservationBot, play_with_bot


class ObservationTest(unittest.TestCase):
    def test_shape_dtype_and_range(self):
        env = FlappyEnv(seed=0)
        obs = env.reset()
        self.assertEqual(obs.shape, (FlappyEnv.OBS_SIZE,))
        self.assertEqual(obs.dtype, np.float32)
        rng = np.random.default_rng(0)
        for _ in range(1500):
            obs, _, term, trunc, _ = env.step(int(rng.random() < 0.1))
            self.assertTrue(np.all(np.abs(obs) <= 2.0), obs)
            if term or trunc:
                obs = env.reset()

    def test_values_describe_the_next_pipes(self):
        env = FlappyEnv(seed=0)
        env.reset()
        w = env.world
        w.y, w.vy = 150.0, 0.0
        front = S.BIRD_X + S.HIT_W / 2
        w.pipes = [Pipe(front + 100.0, 250.0), Pipe(front + 270.0, 120.0)]
        obs = env.observe()
        self.assertAlmostEqual(obs[0], (150.0 - S.GROUND_Y / 2) / (S.GROUND_Y / 2), places=5)
        self.assertAlmostEqual(obs[1], 0.0)
        self.assertAlmostEqual(obs[2], 100.0 / FlappyEnv.DX_SCALE, places=5)
        self.assertAlmostEqual(obs[3], 100.0 / FlappyEnv.DY_SCALE, places=5)     # gap is below
        self.assertAlmostEqual(obs[4], 270.0 / FlappyEnv.DX_SCALE, places=5)
        self.assertAlmostEqual(obs[5], -30.0 / FlappyEnv.DY_SCALE, places=5)     # gap is above

    def test_a_missing_second_pipe_is_filled_with_a_neutral_value(self):
        env = FlappyEnv(seed=0)
        env.reset()
        env.world.pipes = [Pipe(200.0, 200.0)]
        obs = env.observe()
        self.assertEqual((obs[4], obs[5]), (1.0, 0.0))

    def test_pipes_already_passed_are_not_observed(self):
        env = FlappyEnv(seed=0)
        env.reset()
        env.world.pipes = [Pipe(0.0, 300.0, passed=True), Pipe(180.0, 150.0)]
        obs = env.observe()
        self.assertGreater(obs[2], 0.0)
        self.assertAlmostEqual(obs[3], (150.0 - env.world.y) / FlappyEnv.DY_SCALE, places=5)


class StepTest(unittest.TestCase):
    def test_surviving_step_pays_the_alive_reward_for_every_frame(self):
        env = FlappyEnv(EnvConfig(frame_skip=2, rewards=RewardConfig(0.1, 1.0, 5.0, 0.0)), seed=0)
        env.reset()
        env.world.y = 150.0
        _, reward, term, trunc, info = env.step(Action.NOTHING)
        self.assertAlmostEqual(reward, 0.2)
        self.assertFalse(term or trunc)
        self.assertEqual(info["score"], 0)

    def test_flap_penalty_is_charged_once_per_flap(self):
        env = FlappyEnv(EnvConfig(frame_skip=3, rewards=RewardConfig(0.0, 0.0, 0.0, 0.5)), seed=0)
        env.reset()
        env.world.y = 150.0
        _, reward, *_ = env.step(Action.FLAP)
        self.assertAlmostEqual(reward, -0.5)

    def test_a_crash_ends_the_episode_with_the_death_penalty(self):
        cfg = EnvConfig(frame_skip=2, rewards=RewardConfig(0.1, 1.0, 5.0, 0.0))
        env = FlappyEnv(cfg, seed=0)
        env.reset()
        rewards, term = [], False
        for _ in range(200):                                  # never flapping -> hits the ground
            _, r, term, trunc, _ = env.step(Action.NOTHING)
            rewards.append(r)
            if term:
                break
        self.assertTrue(term)
        self.assertLess(rewards[-1], 0.0)                     # alive reward - 5.0
        self.assertTrue(all(r > 0 for r in rewards[:-1]))

    def test_truncation_after_max_steps(self):
        env = FlappyEnv(seed=0, max_steps=5)
        env.reset()
        env.world.pipes = [Pipe(5000.0, 200.0)]
        for i in range(5):
            env.world.y, env.world.vy = 150.0, 0.0
            _, _, term, trunc, _ = env.step(Action.NOTHING)
            self.assertEqual((term, trunc), (False, i == 4))

    def test_on_frame_is_called_once_per_simulated_frame(self):
        env = FlappyEnv(EnvConfig(frame_skip=4), seed=0)
        env.reset()
        env.world.y = 150.0
        calls = []
        env.step(Action.NOTHING, on_frame=calls.append)
        self.assertEqual(len(calls), 4)
        self.assertTrue(all(c is env for c in calls))

    def test_reset_with_a_seed_repeats_the_game(self):
        env = FlappyEnv(seed=1)
        first = [env.reset(seed=4)] + [env.step(int(i % 17 == 0))[0] for i in range(40)]
        second = [env.reset(seed=4)] + [env.step(int(i % 17 == 0))[0] for i in range(40)]
        for a, b in zip(first, second):
            self.assertTrue(np.array_equal(a, b))

    def test_frame_skip_does_not_change_the_physics(self):
        a = FlappyEnv(EnvConfig(frame_skip=2), seed=3)
        b = FlappyEnv(EnvConfig(frame_skip=1), seed=3)
        a.reset(seed=3)
        b.reset(seed=3)
        for env in (a, b):
            env.world.pipes = [Pipe(5000.0, 200.0)]
        a.step(Action.FLAP)
        b.step(Action.FLAP)
        b.step(Action.NOTHING)
        self.assertAlmostEqual(a.world.y, b.world.y)
        self.assertAlmostEqual(a.world.vy, b.world.vy)


class SolvabilityTest(unittest.TestCase):
    def test_a_scripted_bot_that_sees_only_the_observation_passes_many_pipes(self):
        scores = []
        for seed in range(8):
            env = FlappyEnv(EnvConfig(frame_skip=2), max_steps=4000, seed=seed)
            scores.append(play_with_bot(env, seed, 4000)["score"])
        self.assertGreater(np.mean(scores), 40, scores)       # the game is fair and winnable
        self.assertGreater(max(scores), 80, scores)

    def test_doing_nothing_scores_nothing(self):
        env = FlappyEnv(seed=0)
        result = play_with_bot(env, 0, 500, bot=type("Idle", (), {"act": lambda s, o: 0})())
        self.assertEqual(result["score"], 0)
        self.assertTrue(result["terminated"])


if __name__ == "__main__":
    unittest.main()
