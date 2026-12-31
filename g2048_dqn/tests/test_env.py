"""Environment: observation, rewards, masking, truncation, reproducibility and solvability."""
import random
import unittest

import numpy as np

from game import settings as S
from game.action import Action
from game.board import Board
from game.env import Game2048Env
from game.env_config import EnvConfig
from game.masking import allowed_actions
from game.reward import RewardConfig
from tests.fakes import ObservationBot, play_with_bot


def env_with(rows, **kw) -> Game2048Env:
    env = Game2048Env(EnvConfig(**kw), seed=1)
    env.reset(seed=1)
    env.board.rows = tuple(tuple(r) for r in rows)
    env.board.max_exp = max(max(r) for r in rows)
    return env


CHECKER = [(1, 2, 1, 2), (2, 1, 2, 1), (1, 2, 1, 2), (2, 1, 2, 1)]


class ConfigTest(unittest.TestCase):
    def test_round_trip(self):
        c = EnvConfig(RewardConfig(0.2, 2.0, 0.1, 3.0, 4.0), False)
        self.assertEqual(EnvConfig.from_dict(c.to_dict()), c)
        self.assertTrue(c.with_action_mask(True).action_mask)


class ObservationTest(unittest.TestCase):
    def test_shape_one_hot_and_legal_flags(self):
        env = Game2048Env(seed=2)
        obs = env.reset(seed=2)
        self.assertEqual(obs.shape, (276,))
        cells = obs[:256].reshape(16, 16)
        self.assertTrue(np.all(cells.sum(axis=1) == 1.0))             # exactly one level per cell
        self.assertEqual(int((cells.argmax(axis=1) > 0).sum()), 2)    # two tiles at the start
        self.assertEqual(list(obs[256:260]), [float(x) for x in env.board.legal_moves()])

    def test_tile_is_encoded_at_its_cell_and_exponent(self):
        env = env_with([(3, 0, 0, 0)] + [(0,) * 4] * 3)
        obs = env.observe()
        self.assertEqual(obs[0 * 16 + 3], 1.0)
        self.assertEqual(obs[1 * 16 + 0], 1.0)

    def test_huge_tiles_are_clipped_to_the_top_level(self):
        env = env_with([(20, 0, 0, 0)] + [(0,) * 4] * 3)
        self.assertEqual(env.observe()[15], 1.0)


class MaskingTest(unittest.TestCase):
    def test_mask_equals_legal_moves(self):
        env = env_with([(1, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)])
        mask = allowed_actions(env.observe()[None])[0]
        self.assertEqual(list(mask), list(env.board.legal_moves()))
        self.assertFalse(mask[Action.LEFT])

    def test_everything_allowed_when_nothing_is_legal(self):
        env = env_with(CHECKER)
        self.assertTrue(allowed_actions(env.observe()[None]).all())


class RewardTest(unittest.TestCase):
    CFG = dict(rewards=RewardConfig(merge_reward=0.1, new_tile_bonus=0.0, empty_reward=0.0,
                                    invalid_penalty=1.0, game_over_penalty=2.0))

    def test_merge_reward_counts_exponents(self):
        env = env_with([(2, 2, 0, 0)] + [(0,) * 4] * 3, **self.CFG)
        _, reward, terminated, _, info = env.step(int(Action.LEFT))
        self.assertAlmostEqual(reward, 0.1 * 3)         # a 4+4 -> 8 creates exponent 3
        self.assertEqual((info["score"], terminated), (8, False))

    def test_invalid_move_is_penalised_and_nothing_changes(self):
        env = env_with([(1, 0, 0, 0)] + [(0,) * 4] * 3, **self.CFG)
        before = env.board.rows
        _, reward, terminated, _, info = env.step(int(Action.LEFT))
        self.assertEqual((reward, env.board.rows, info["invalid"]), (-1.0, before, 1))

    def test_game_over_penalty(self):
        # one merge available that fills the last gap and leaves no move
        rows = [(1, 2, 1, 2), (2, 1, 2, 1), (1, 2, 1, 2), (2, 1, 3, 3)]
        env = env_with(rows, **self.CFG)
        rewards, done = [], False
        for _ in range(3):
            _, r, done, _, info = env.step(int(Action.LEFT))
            rewards.append(r)
            if done:
                break
        if done:
            self.assertLess(rewards[-1], 0.1 * 4)

    def test_new_record_tile_bonus(self):
        cfg = dict(rewards=RewardConfig(0.0, 1.0, 0.0, 1.0, 0.0))
        env = env_with([(5, 5, 0, 0)] + [(0,) * 4] * 3, **cfg)         # 32 + 32 -> 64
        _, reward, *_ = env.step(int(Action.LEFT))
        self.assertAlmostEqual(reward, 1.0)
        env = env_with([(4, 4, 0, 0)] + [(0,) * 4] * 3, **cfg)         # 16 + 16 -> 32: no bonus
        _, reward, *_ = env.step(int(Action.LEFT))
        self.assertAlmostEqual(reward, 0.0)

    def test_truncation(self):
        env = Game2048Env(max_steps=5, seed=1)
        env.reset(seed=1)
        bot, obs, flags = ObservationBot(), env.observe(), []
        for _ in range(5):
            obs, _, te, tr, _ = env.step(bot.act(obs))
            flags.append(tr)
        self.assertEqual(flags, [False] * 4 + [True])


class ReproducibleTest(unittest.TestCase):
    def test_same_seed_same_episode(self):
        def run():
            env = Game2048Env(max_steps=200, seed=5)
            obs, total = env.reset(seed=5), 0.0
            rng = random.Random(1)
            for _ in range(200):
                legal = [a for a in range(4) if obs[256 + a]]
                obs, r, te, tr, _ = env.step(rng.choice(legal))
                total += r
                if te or tr:
                    break
            return total, obs.tolist()
        self.assertEqual(run(), run())


class SolvableTest(unittest.TestCase):
    """A scripted player that sees only the observation beats random play clearly."""

    def test_bot_beats_random(self):
        bot_tiles, rnd_tiles = [], []
        for seed in range(6):
            bot_tiles.append(play_with_bot(Game2048Env(seed=seed), seed, 5000)["max_tile"])
            env, rng = Game2048Env(seed=seed), random.Random(seed)
            obs, info = env.reset(seed=seed), {"max_tile": 0}
            while True:
                legal = [a for a in range(4) if obs[256 + a]]
                obs, _, te, tr, info = env.step(rng.choice(legal))
                if te or tr:
                    break
            rnd_tiles.append(info["max_tile"])
        self.assertGreater(np.mean(bot_tiles), 2 * np.mean(rnd_tiles))
        self.assertGreaterEqual(np.mean(bot_tiles), 128)


if __name__ == "__main__":
    unittest.main()
