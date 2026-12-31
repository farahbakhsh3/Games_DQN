"""Environment: observation, rewards, truncation, reproducibility and solvability."""
import unittest

import numpy as np

from game import settings as S
from game.action import Action
from game.env import RaceEnv
from game.env_config import EnvConfig
from game.reward import RewardConfig
from game.world import Car
from tests.fakes import ObservationBot, play_with_bot


def quiet_env(**kw) -> RaceEnv:
    env = RaceEnv(EnvConfig(frame_skip=kw.pop("frame_skip", 1)), seed=1, **kw)
    env.reset(seed=1)
    env.world.cars = []
    env.world._cursor = 1e9
    return env


class ConfigTest(unittest.TestCase):
    def test_round_trip(self):
        c = EnvConfig(2, 5, 2, 4, RewardConfig(1.5, 2.0, 0.1, 0.03, 4.0, 6.0, 12.0))
        self.assertEqual(EnvConfig.from_dict(c.to_dict()), c)
        self.assertEqual(c.with_frame_skip(7).frame_skip, 7)
        d = c.with_start_stage(3)
        self.assertEqual((d.start_stage_min, d.start_stage_max), (3, 3))


class ObservationTest(unittest.TestCase):
    def test_shape_and_range(self):
        env = RaceEnv(EnvConfig(), max_steps=400, seed=2)
        obs = env.reset(seed=2)
        self.assertEqual(obs.shape, (31,))
        rng = np.random.default_rng(0)
        for _ in range(400):
            obs, *_rest = env.step(int(rng.integers(9)))
            self.assertEqual(obs.shape, (31,))
            self.assertTrue(np.all(np.isfinite(obs)))
            self.assertLessEqual(float(np.abs(obs).max()), 5.0 + 1e-6)

    def test_free_road_reads_as_free(self):
        env = quiet_env()
        obs = env.observe()
        self.assertTrue(np.all(obs[25:31] == 1.0))
        self.assertEqual(obs[0], 0.0)

    def test_car_ahead_shows_in_my_band_and_ttc(self):
        env = quiet_env()
        w = env.world
        w.v, w.x = 40.0, -1.5
        w.cars = [Car(w.s + 50.0, 1, 10.0, 0)]
        obs = env.observe()
        self.assertLess(obs[26], 1.0)              # same band
        self.assertLess(obs[29], 1.0)              # closing -> finite time to collision
        self.assertEqual(obs[25], 1.0)             # nothing in the left band
        self.assertLess(obs[13 + 3 * 1], 1.0)      # per-lane distance

    def test_fog_hides_far_cars(self):
        env = quiet_env()
        w = env.world
        w.stage = 3                                # fog
        w.x = -1.5
        w.cars = [Car(w.s + 100.0, 1, 10.0, 0)]
        self.assertEqual(env.observe()[26], 1.0)
        self.assertLess(env.observe()[7], 1.0)


class RewardTest(unittest.TestCase):
    def test_overtake_and_crash_rewards(self):
        env = quiet_env()
        env.config = EnvConfig(1, 8, 1, 1, RewardConfig(1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        w = env.world
        w.v, w.x = 40.0, -1.5
        w.cars = [Car(w.s + 8, 2, 10.0, 0)]
        total = sum(env.step(int(Action.STRAIGHT_COAST))[1] for _ in range(60))
        self.assertAlmostEqual(total, 1.0)

        env = quiet_env()
        env.config = EnvConfig(1, 8, 1, 1, RewardConfig(1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        w = env.world
        w.v, w.x = 40.0, -1.5
        w.cars = [Car(w.s + 6, 1, 5.0, 0)]
        total = sum(env.step(int(Action.STRAIGHT_COAST))[1] for _ in range(10))
        self.assertAlmostEqual(total, -1.0)

    def test_game_over_is_terminal_and_penalised(self):
        env = quiet_env()
        env.config = EnvConfig(1, 8, 1, 1, RewardConfig(1.0, 1.0, 0.0, 0.0, 0.0, 5.0, 0.0))
        env.world.stage_time = 0.05
        terminated, reward, info = False, 0.0, {}
        for _ in range(5):
            _, reward, terminated, _, info = env.step(int(Action.STRAIGHT_COAST))
            if terminated:
                break
        self.assertTrue(terminated and info["game_over"])
        self.assertAlmostEqual(reward, -5.0)

    def test_truncation(self):
        env = RaceEnv(EnvConfig(), max_steps=5, seed=1)
        env.reset(seed=1)
        flags = [env.step(int(Action.STRAIGHT_GAS))[3] for _ in range(5)]
        self.assertEqual(flags, [False] * 4 + [True])

    def test_frame_skip_holds_the_action(self):
        a, b = quiet_env(frame_skip=1), quiet_env(frame_skip=3)
        for _ in range(3):
            a.step(int(Action.STRAIGHT_GAS))
        b.step(int(Action.STRAIGHT_GAS))
        self.assertAlmostEqual(a.world.v, b.world.v)

    def test_start_stage_range(self):
        cfg = EnvConfig(3).with_start_stage(2, 4)
        stages = set()
        env = RaceEnv(cfg, seed=0)
        for i in range(60):
            env.reset(seed=i)
            stages.add(env.world.stage)
        self.assertEqual(stages, {2, 3, 4})


class ReproducibleTest(unittest.TestCase):
    def test_same_seed_same_episode(self):
        def run():
            env = RaceEnv(EnvConfig(), max_steps=300, seed=5)
            obs, total = env.reset(seed=5), 0.0
            for i in range(300):
                obs, r, te, tr, _ = env.step(i % 9)
                total += r
                if te or tr:
                    break
            return total, obs.tolist()
        self.assertEqual(run(), run())


class StackTest(unittest.TestCase):
    def test_stacked_observation(self):
        env = RaceEnv(EnvConfig(frame_skip=1, stack=3), seed=1)
        obs = env.reset(seed=1)
        self.assertEqual((obs.shape, env.obs_size), ((93,), 93))
        self.assertTrue(np.array_equal(obs[:31], obs[31:62]))        # history starts as copies
        second, *_ = env.step(int(Action.STRAIGHT_GAS))
        self.assertTrue(np.array_equal(second[31:62], obs[:31]))     # newest first
        self.assertEqual(EnvConfig.from_dict(EnvConfig(stack=3).to_dict()).stack, 3)


class SolvableTest(unittest.TestCase):
    """A scripted driver that sees only the observation clears stages: the game can be learnt."""

    def test_bot_clears_several_stages(self):
        results = [play_with_bot(RaceEnv(EnvConfig(frame_skip=3), max_steps=4000, seed=s), s, 4000)
                   for s in range(6)]
        mean_stage = np.mean([r["stage"] for r in results])
        mean_cars = np.mean([r["score"] for r in results])
        self.assertGreater(mean_stage, 4.0)
        self.assertGreater(mean_cars, 60)

    def test_doing_nothing_loses(self):
        env = RaceEnv(EnvConfig(frame_skip=3), max_steps=3000, seed=1)
        env.reset(seed=1)
        info = {}
        for _ in range(3000):
            _, _, te, tr, info = env.step(int(Action.STRAIGHT_COAST))
            if te or tr:
                break
        self.assertTrue(info["game_over"])
        self.assertEqual(info["stage"], 1)


if __name__ == "__main__":
    unittest.main()
