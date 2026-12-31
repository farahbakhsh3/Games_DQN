"""Environment: observation, look-ahead, masking, rewards, truncation and solvability."""
import random
import unittest

import numpy as np

from game import settings as S
from game.action import Action
from game.env import TetrisEnv
from game.env_config import EnvConfig
from game.masking import LEGAL, allowed_actions
from game.reward import RewardConfig
from game.tetris import Tetris
from tests.fakes import ObservationBot, play_with_bot
from tests.test_game import game_with

BASE = TetrisEnv.BOARD + 14


def env_with(game: Tetris, **kw) -> TetrisEnv:
    env = TetrisEnv(EnvConfig(**kw), seed=1)
    env.reset(seed=1)
    env.game = game
    return env


class ConfigTest(unittest.TestCase):
    def test_round_trip(self):
        c = EnvConfig(RewardConfig(2.0, 0.2, 0.5, 0.1, 0.1, 3.0, 4.0), False)
        self.assertEqual(EnvConfig.from_dict(c.to_dict()), c)
        self.assertTrue(c.with_action_mask(True).action_mask)


class ObservationTest(unittest.TestCase):
    def test_layout(self):
        env = TetrisEnv(seed=2)
        obs = env.reset(seed=2)
        self.assertEqual(obs.shape, (454,))
        self.assertEqual(TetrisEnv.OBS_SIZE, 454)
        self.assertEqual(obs[:200].sum(), 0)                          # empty board
        self.assertEqual(obs[200:207].sum(), 1.0)                     # one current piece
        self.assertEqual(obs[207:214].sum(), 1.0)                     # one next piece
        self.assertEqual(LEGAL.start, BASE)
        self.assertEqual(int(obs[LEGAL].sum()), len(env.game.legal_actions()))

    def test_board_and_pieces_are_encoded(self):
        g = game_with(["#........."], "T", "I")
        obs = env_with(g).observe()
        self.assertEqual(obs[(S.ROWS - 1) * S.COLS], 1.0)
        self.assertEqual(obs[200 + 2], 1.0)                           # T is the third kind
        self.assertEqual(obs[207 + 0], 1.0)                           # next = I

    def test_lookahead_matches_the_real_afterstate(self):
        rng = random.Random(0)
        env = TetrisEnv(seed=3)
        env.reset(seed=3)
        for _ in range(40):
            obs = env.observe()
            for a in env.game.legal_actions()[:12]:
                probe = env.game.copy()
                probe.place(a)
                f = obs[BASE + S.ACTIONS + 5 * a:BASE + S.ACTIONS + 5 * a + 5]
                expected = [probe.lines - env.game.lines, probe.holes, probe.bumpiness,
                            probe.max_height]
                got = [f[0] * 4, f[1] * 20, f[2] * 40, f[3] * 20]
                np.testing.assert_allclose(got, expected, atol=1e-4)
            legal = env.game.legal_actions()
            if not legal:
                break
            env.step(rng.choice(legal))

    def test_game_over_observation_has_no_legal_actions(self):
        g = Tetris(1)
        g.game_over = True
        obs = env_with(g).observe()
        self.assertEqual(obs[LEGAL].sum(), 0)


class MaskingTest(unittest.TestCase):
    def test_mask_equals_legal_actions(self):
        env = TetrisEnv(seed=4)
        obs = env.reset(seed=4)
        mask = allowed_actions(obs[None])[0]
        self.assertEqual([i for i in range(S.ACTIONS) if mask[i]], env.game.legal_actions())

    def test_everything_allowed_when_nothing_is_legal(self):
        g = Tetris(1)
        g.game_over = True
        self.assertTrue(allowed_actions(env_with(g).observe()[None]).all())


class RewardTest(unittest.TestCase):
    PLAIN = RewardConfig(line_reward=1.0, survive_reward=0.0, hole_penalty=0.0, bump_penalty=0.0,
                         height_penalty=0.0, invalid_penalty=1.0, game_over_penalty=2.0)

    def test_line_rewards(self):
        env = env_with(game_with(["#########."], "I"), rewards=self.PLAIN)
        _, reward, *_ = env.step(Action.encode(1, 9))
        self.assertAlmostEqual(reward, 1.0)
        env = env_with(game_with(["#########."] * 4, "I"), rewards=self.PLAIN)
        _, reward, *_ = env.step(Action.encode(1, 9))
        self.assertAlmostEqual(reward, 8.0)

    def test_hole_penalty(self):
        cfg = RewardConfig(0.0, 0.0, 0.5, 0.0, 0.0, 1.0, 2.0)
        env = env_with(game_with(["..#......."], "O"), rewards=cfg)
        _, reward, *_ = env.step(Action.encode(0, 1))                # lands on the bump: leaves holes
        self.assertLess(reward, 0.0)

    def test_invalid_action_is_penalised_and_changes_nothing(self):
        env = env_with(game_with([], "O"), rewards=self.PLAIN)
        before = env.game.grid.copy()
        _, reward, *_, info = env.step(Action.encode(0, 9))
        self.assertEqual((reward, info["invalid"], info["score"]), (-1.0, 1, 0))
        self.assertTrue(np.array_equal(env.game.grid, before))

    def test_survive_reward(self):
        cfg = RewardConfig(0.0, 0.1, 0.0, 0.0, 0.0, 1.0, 2.0)
        env = env_with(game_with([], "O"), rewards=cfg)
        _, reward, *_ = env.step(Action.encode(0, 0))
        self.assertAlmostEqual(reward, 0.1)

    def test_game_over_is_terminal_and_penalised(self):
        g = Tetris(1)
        g.grid[2:, ::2] = 1                                        # tall comb: only the top rows are free
        g.current, g.next = "O", "O"
        env = env_with(g, rewards=self.PLAIN)
        terminated, reward = False, 0.0
        for _ in range(12):
            legal = env.game.legal_actions()
            if not legal:
                break
            _, reward, terminated, *_ = env.step(legal[0])
            if terminated:
                break
        self.assertTrue(terminated and env.game.game_over)
        self.assertAlmostEqual(reward, -2.0)

    def test_truncation(self):
        env = TetrisEnv(max_steps=5, seed=1)
        obs = env.reset(seed=1)
        bot, flags = ObservationBot(), []
        for _ in range(5):
            obs, _, te, tr, _ = env.step(bot.act(obs))
            flags.append(tr)
        self.assertEqual(flags, [False] * 4 + [True])


class ReproducibleTest(unittest.TestCase):
    def test_same_seed_same_episode(self):
        def run():
            env = TetrisEnv(max_steps=150, seed=5)
            obs, total, rng = env.reset(seed=5), 0.0, random.Random(1)
            for _ in range(150):
                legal = [a for a in range(S.ACTIONS) if obs[BASE + a]]
                obs, r, te, tr, _ = env.step(rng.choice(legal))
                total += r
                if te or tr:
                    break
            return total, obs.tolist()
        self.assertEqual(run(), run())


class SolvableTest(unittest.TestCase):
    """A scripted player that sees only the observation never dies: the game is learnable."""

    def test_bot_survives_and_clears_lines(self):
        for seed in range(3):
            result = play_with_bot(TetrisEnv(seed=seed), seed, 600)
            self.assertFalse(result["game_over"])
            self.assertGreater(result["lines"], 200)                  # 600 pieces = at most 240 lines

    def test_random_play_dies_quickly(self):
        env, rng = TetrisEnv(seed=1), random.Random(1)
        obs, steps = env.reset(seed=1), 0
        while True:
            legal = [a for a in range(S.ACTIONS) if obs[BASE + a]]
            obs, _, te, tr, info = env.step(rng.choice(legal))
            steps += 1
            if te or tr:
                break
        self.assertTrue(te)
        self.assertLess(info["score"], 20)


if __name__ == "__main__":
    unittest.main()
