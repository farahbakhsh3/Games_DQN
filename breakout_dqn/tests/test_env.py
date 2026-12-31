import unittest

import numpy as np

from game import settings as S
from game.action import Action
from game.env import OBS_SIZE, SCALARS, BreakoutEnv, game_from_obs, observe_game
from game.env_config import EnvConfig
from game.reward import RewardConfig
from tests.fakes import TrackerBot, play_with_bot


class ConfigTest(unittest.TestCase):
    def test_round_trip(self):
        c = EnvConfig(RewardConfig(brick_reward=2.0, life_penalty=3.0), lives=5, frame_skip=3)
        self.assertEqual(EnvConfig.from_dict(c.to_dict()), c)

    def test_missing_keys_use_defaults(self):
        self.assertEqual(EnvConfig.from_dict({}), EnvConfig())


class ObservationTest(unittest.TestCase):
    def test_shape_and_range(self):
        env = BreakoutEnv(seed=1)
        o = env.reset(1)
        self.assertEqual(o.shape, (OBS_SIZE,))
        self.assertEqual(OBS_SIZE, 119)
        self.assertEqual(o.dtype, np.float32)
        for _ in range(300):
            o = env.step(np.random.randint(3))[0]
            self.assertTrue((o >= -1.001).all() and (o <= 1.001).all())

    def test_bricks_and_columns(self):
        env = BreakoutEnv(seed=1)
        o = env.reset(1)
        self.assertEqual(o[SCALARS:SCALARS + 96].sum(), 96)
        self.assertTrue(np.allclose(o[SCALARS + 96:], 1.0))
        env.game.bricks[0] = 0
        env.game.remaining -= 1
        o = env.observe()
        self.assertEqual(o[SCALARS], 0.0)
        self.assertAlmostEqual(float(o[SCALARS + 96]), 7 / 8, places=6)

    def test_serving_flag(self):
        env = BreakoutEnv(seed=1)
        self.assertEqual(env.reset(1)[10], 1.0)

    def test_game_can_be_rebuilt_from_the_observation(self):
        env = BreakoutEnv(seed=4)
        env.reset(4)
        for _ in range(400):
            env.step(TrackerBot().act(env.observe()))
        g = env.game
        r = game_from_obs(env.observe())
        for name in ("paddle_x", "x", "y", "vx", "vy"):
            self.assertAlmostEqual(getattr(r, name), getattr(g, name), delta=0.05)
        self.assertEqual(r.bricks, g.bricks)
        self.assertEqual(r.remaining, g.remaining)
        self.assertAlmostEqual(r.speed, g.speed, delta=0.05)
        self.assertEqual(r.lives, g.lives)


class StepTest(unittest.TestCase):
    def test_a_decision_is_frame_skip_physics_steps(self):
        env = BreakoutEnv(EnvConfig(frame_skip=3), seed=1)
        env.reset(1)
        env.step(0)
        self.assertEqual(env.game.steps, 3)

    def test_actions_move_the_paddle(self):
        env = BreakoutEnv(seed=1)
        env.reset(1)
        x0 = env.game.paddle_x
        env.step(Action.RIGHT)
        self.assertEqual(env.game.paddle_x, x0 + 2 * S.PADDLE_SPEED)
        env.step(Action.LEFT)
        env.step(Action.LEFT)
        self.assertEqual(env.game.paddle_x, x0 - 2 * S.PADDLE_SPEED)

    def test_reward_pieces(self):
        env = BreakoutEnv(EnvConfig(RewardConfig(time_penalty=0.0, track_penalty=0.0)), seed=2)
        env.reset(2)
        total_miss = 0.0
        for _ in range(3000):
            _, r, terminated, _, info = env.step(Action.STAY)
            if r < -1.0:
                total_miss = r
            if terminated:
                break
        self.assertAlmostEqual(total_miss, -2.0, places=6)       # life_penalty
        self.assertTrue(terminated)
        self.assertEqual(info["lives"], 0)

    def test_brick_reward_is_points_over_three(self):
        cfg = EnvConfig(RewardConfig(time_penalty=0.0, track_penalty=0.0, paddle_hit_reward=0.0))
        env = BreakoutEnv(cfg, seed=2)
        env.reset(2)
        g = env.game
        while g.serving:
            g.step(0)
        g.bricks = [0] * S.BRICKS
        g.bricks[0 * S.BRICK_COLS + 5] = 1                         # top row brick = 7 points
        g.bricks[S.BRICK_COLS * 7] = 1
        g.remaining = 2
        g.x, g.y, g.vx, g.vy = 5 * S.BRICK_W + 20, S.BRICK_TOP + S.BRICK_H + 6, 0.0, -6.0
        _, r, *_ = env.step(0)
        self.assertAlmostEqual(r, 7 / 3.0, places=5)

    def test_truncation_at_max_steps(self):
        env = BreakoutEnv(seed=1, max_steps=5)
        env.reset(1)
        flags = [env.step(0)[3] for _ in range(5)]
        self.assertEqual(flags, [False] * 4 + [True])

    def test_reset_is_reproducible(self):
        a, b = BreakoutEnv(), BreakoutEnv()
        for env in (a, b):
            env.reset(7)
        for i in range(500):
            ra = a.step(i % 3)
            rb = b.step(i % 3)
            self.assertTrue(np.array_equal(ra[0], rb[0]))
            self.assertEqual(ra[1], rb[1])


class BotTest(unittest.TestCase):
    def test_observation_is_enough_to_track_the_ball(self):
        env = BreakoutEnv(max_steps=4000)
        results = [play_with_bot(env, seed, 4000) for seed in range(3)]
        for r in results:
            self.assertFalse(r["game_over"])
            self.assertEqual(r["lives"], 3)
            self.assertGreater(r["bricks"], 80)

    def test_staying_put_is_much_worse_than_tracking(self):
        class Idle:
            def act(self, obs):
                return Action.STAY
        env = BreakoutEnv(max_steps=4000)
        idle = play_with_bot(env, 1, 4000, Idle())
        tracking = play_with_bot(env, 1, 4000)
        self.assertTrue(idle["game_over"])
        self.assertGreater(tracking["score"], idle["score"] * 3)


if __name__ == "__main__":
    unittest.main()
