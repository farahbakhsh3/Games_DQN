import random
import unittest

import numpy as np

from game import settings as S
from game.action import Action
from game.env import LunarEnv
from game.env_config import EnvConfig
from game.reward import RewardConfig
from tests.fakes import LinearQAgent, ObservationBot, play_with_bot


class ObservationTest(unittest.TestCase):
    def test_shape_dtype_and_range(self):
        env = LunarEnv(seed=0)
        obs = env.reset()
        self.assertEqual((obs.shape, obs.dtype), ((LunarEnv.OBS_SIZE,), np.float32))
        rng = np.random.default_rng(0)
        for _ in range(3000):
            obs, _, term, trunc, _ = env.step(int(rng.integers(4)))
            self.assertTrue(np.all(np.abs(obs) <= 2.0), obs)
            if term or trunc:
                obs = env.reset()

    def test_values_describe_the_flight(self):
        env = LunarEnv(seed=3)
        env.reset()
        w, t = env.world, env.world.terrain
        w.x, w.y, w.vx, w.vy, w.angle, w.angvel = t.pad_x + 2.0, t.pad_y + 5.7, -1.0, -2.0, 0.1, 0.3
        obs = env.observe()
        self.assertAlmostEqual(obs[0], 0.2, places=5)                  # 2 u right of the pad
        self.assertAlmostEqual(obs[1], 0.5, places=5)                  # feet 5 u above it
        self.assertAlmostEqual(obs[2], -0.25, places=5)
        self.assertAlmostEqual(obs[3], -0.5, places=5)
        self.assertAlmostEqual(obs[4], 0.1 / np.pi, places=5)
        self.assertAlmostEqual(obs[5], 0.1, places=5)
        self.assertEqual(obs[9], 0.0)                                  # not above the pad
        w.x = t.pad_x
        self.assertEqual(env.observe()[9], 1.0)

    def test_look_ahead_sees_where_a_free_fall_would_end(self):
        env = LunarEnv(seed=3)
        env.reset()
        w, t = env.world, env.world.terrain
        w.x, w.y, w.vx, w.vy, w.angle = t.pad_x - 3.0, t.pad_y + 4.0, 1.5, 0.0, 0.0
        obs = env.observe()
        impact_x, impact_vy, when = t.predict_impact(w.x, w.y, w.vx, w.vy)
        self.assertAlmostEqual(obs[10], (impact_x - t.pad_x) / 10.0, places=5)
        self.assertAlmostEqual(obs[11], impact_vy / 4.0, places=5)
        self.assertAlmostEqual(obs[12], when / 6.0, places=5)
        self.assertLess(obs[11], 0.0)                                  # it would be falling


class StepTest(unittest.TestCase):
    def test_frame_skip_holds_the_action_for_every_frame(self):
        a = LunarEnv(EnvConfig(frame_skip=3), seed=1)
        b = LunarEnv(EnvConfig(frame_skip=1), seed=1)
        a.reset(seed=1)
        b.reset(seed=1)
        a.step(Action.MAIN)
        for _ in range(3):
            b.step(Action.MAIN)
        self.assertAlmostEqual(a.world.y, b.world.y)
        self.assertAlmostEqual(a.world.vy, b.world.vy)
        self.assertEqual(a.steps, 1)
        self.assertEqual(b.steps, 3)

    def test_on_frame_is_called_once_per_physics_frame(self):
        env = LunarEnv(EnvConfig(frame_skip=4), seed=0)
        env.reset()
        calls = []
        env.step(Action.NOOP, on_frame=calls.append)
        self.assertEqual(len(calls), 4)
        self.assertTrue(all(c is env for c in calls))

    def test_reward_is_potential_difference_minus_fuel(self):
        cfg = EnvConfig(frame_skip=1, rewards=RewardConfig(10.0, 5.0, 3.0, 0.0, 0.5, 0.25, 10.0, 10.0))
        env = LunarEnv(cfg, seed=2)
        env.reset(seed=2)
        before = env._shaping()
        _, reward, term, _, _ = env.step(Action.MAIN)
        self.assertFalse(term)
        self.assertAlmostEqual(reward, env._shaping() - before - 0.5, places=6)
        env.reset(seed=2)
        before = env._shaping()
        _, reward, *_ = env.step(Action.ROTATE_LEFT)
        self.assertAlmostEqual(reward, env._shaping() - before - 0.25, places=6)

    def test_a_crash_pays_the_penalty_and_a_landing_the_bonus(self):
        env = LunarEnv(EnvConfig(frame_skip=1), seed=3)
        env.reset(seed=3)
        crash_rewards = []
        while True:
            _, r, term, trunc, info = env.step(Action.NOOP)
            crash_rewards.append(r)
            if term or trunc:
                break
        self.assertTrue(info["crashed"] and not info["landed"])
        self.assertEqual(info["score"], 0.0)
        self.assertLess(crash_rewards[-1], -5.0)
        # a soft touchdown on the pad
        env.reset(seed=3)
        w, t = env.world, env.world.terrain
        w.x, w.vx, w.vy, w.angle, w.angvel = t.pad_x, 0.0, -0.8, 0.0, 0.0
        w.y = t.pad_y - S.FOOT_Y + 0.005
        _, reward, term, _, info = env.step(Action.NOOP)
        self.assertTrue(term and info["landed"])
        self.assertGreater(info["score"], 75.0)
        self.assertGreater(reward, 5.0)

    def test_truncation_after_max_steps(self):
        env = LunarEnv(seed=0, max_steps=5)
        env.reset()
        flags = []
        for _ in range(5):
            env.world.y, env.world.vy = 10.0, 0.0
            _, _, term, trunc, _ = env.step(Action.NOOP)
            flags.append((term, trunc))
        self.assertEqual(flags, [(False, False)] * 4 + [(False, True)])

    def test_reset_with_a_seed_repeats_the_flight(self):
        env = LunarEnv(seed=1)
        runs = []
        for _ in range(2):
            obs = [env.reset(seed=4)] + [env.step(i % 4)[0] for i in range(40)]
            runs.append(obs)
        for a, b in zip(*runs):
            self.assertTrue(np.array_equal(a, b))

    def test_exploration_is_uniform_over_the_four_actions(self):
        agent = LinearQAgent()
        obs = np.random.default_rng(0).normal(size=(4000, LunarEnv.OBS_SIZE)).astype(np.float32)
        actions = agent.act(obs, 1.0, random.Random(0))
        for a in Action:
            self.assertTrue(0.21 < float((actions == a).mean()) < 0.29, a)


class SolvabilityTest(unittest.TestCase):
    def test_a_scripted_pilot_that_sees_only_the_observation_lands(self):
        results = [play_with_bot(LunarEnv(EnvConfig(frame_skip=2), max_steps=1500, seed=s), s, 1500)
                   for s in range(30)]
        landed = sum(r["landed"] for r in results)
        self.assertGreaterEqual(landed, 27, [r["reason"] for r in results])   # fair and winnable
        self.assertGreater(np.mean([r["score"] for r in results]), 80)

    def test_doing_nothing_always_crashes(self):
        env = LunarEnv(seed=0)
        result = play_with_bot(env, 0, 1500, bot=type("Idle", (), {"act": lambda s, o: 0})())
        self.assertTrue(result["crashed"] and not result["landed"])
        self.assertEqual(result["score"], 0.0)

    def test_hovering_forever_is_a_time_out_not_a_crash(self):
        env = LunarEnv(max_steps=30, seed=0)
        env.reset()
        for _ in range(30):
            if env.world.vy < 0:
                action = Action.MAIN
            else:
                action = Action.NOOP
            _, _, term, trunc, info = env.step(action)
        self.assertTrue(trunc and not info["crashed"])


if __name__ == "__main__":
    unittest.main()
