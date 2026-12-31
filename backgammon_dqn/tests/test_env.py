import unittest

import numpy as np

from game import settings as S
from game.action import Action
from game.backgammon import Position, legal_moves
from game.env import OBS_SIZE, BackgammonEnv, observe_position, position_from_obs
from game.env_config import EnvConfig
from game.masking import LEGAL
from game.reward import RewardConfig
from game.policies import heuristic_score
from tests.fakes import LinearQAgent


def play_random(env: BackgammonEnv, rng, max_decisions=5000):
    obs = env.reset()
    info = {}
    for _ in range(max_decisions):
        acts = env.legal_actions()
        assert acts, "a running game must always have a legal action"
        obs, reward, done, trunc, info = env.step(int(rng.choice(acts)))
        if done or trunc:
            return reward, info
    return None, info


class ConfigTest(unittest.TestCase):
    def test_round_trip(self):
        c = EnvConfig(RewardConfig(win_reward=2.0, gammon_bonus=0.5), opponent="random")
        self.assertEqual(EnvConfig.from_dict(c.to_dict()), c)

    def test_bad_opponent_is_rejected(self):
        with self.assertRaises(ValueError):
            EnvConfig(opponent="grandmaster")


class ObservationTest(unittest.TestCase):
    def test_shape_and_range(self):
        env = BackgammonEnv(seed=1)
        o = env.reset(1)
        self.assertEqual(o.shape, (OBS_SIZE,))
        self.assertEqual(OBS_SIZE, 232)
        self.assertTrue((o >= 0).all() and (o <= 1.0).all())

    def test_legal_flags_match_the_rules(self):
        env = BackgammonEnv(seed=2)
        o = env.reset(2)
        flags = np.nonzero(o[LEGAL] > 0.5)[0]
        from_rules = sorted(Action.encode(s, d) for s, d, _ in legal_moves(env.pos, env.rem))
        self.assertEqual(sorted(flags.tolist()), from_rules)

    def test_observation_round_trips_the_position(self):
        env = BackgammonEnv(seed=3)
        o = env.reset(3)
        for _ in range(60):
            o, _, done, _, _ = env.step(env.legal_actions()[0])
            if done:
                break
            p, rem = position_from_obs(o)
            self.assertEqual(p, env.pos)
            self.assertEqual(rem, env.rem)

    def test_dice_slots(self):
        env = BackgammonEnv(seed=4)
        o = env.reset(4)
        slots = [int(np.argmax(o[52 + 7 * k: 52 + 7 * k + 7])) for k in range(4)]
        self.assertEqual(sorted([v for v in slots if v], reverse=True), list(env.rem))


class StepTest(unittest.TestCase):
    def test_illegal_action_raises(self):
        env = BackgammonEnv(seed=5)
        env.reset(5)
        legal = set(env.legal_actions())
        bad = next(a for a in range(Action.count()) if a not in legal)
        with self.assertRaises(ValueError):
            env.step(bad)

    def test_a_move_uses_one_die(self):
        env = BackgammonEnv(seed=6)
        env.reset(6)
        before = len(env.rem)
        if before < 2:
            self.skipTest("the agent rolled a double opening")
        env.step(env.legal_actions()[0])
        self.assertTrue(env.done or len(env.rem) == before - 1 or len(env.rem) < before)

    def test_games_finish_and_rewards_are_terminal_only(self):
        env = BackgammonEnv(EnvConfig(opponent="heuristic"), seed=7)
        rng = np.random.RandomState(0)
        env.reset(7)
        rewards = []
        for _ in range(3000):
            acts = env.legal_actions()
            o, r, done, trunc, info = env.step(int(rng.choice(acts)))
            rewards.append(r)
            if done:
                break
        self.assertTrue(env.done)
        self.assertTrue(all(r == 0.0 for r in rewards[:-1]))
        self.assertIn(rewards[-1], (1.0, 2.0, -1.0, -2.0))

    def test_gammon_flags(self):
        env = BackgammonEnv(seed=8)
        env.reset(8)
        env.pos = Position([0] * 24, off=15, opp_off=0)
        env.done = False
        env._cache = None
        r = env._finish(True)
        self.assertEqual(r, 2.0)
        self.assertTrue(env.gammon)

    def test_truncation(self):
        env = BackgammonEnv(seed=9, max_steps=3)
        env.reset(9)
        flags = []
        for _ in range(3):
            flags.append(env.step(env.legal_actions()[0])[3] or env.done)
        self.assertTrue(flags[-1])

    def test_reset_is_reproducible(self):
        a, b = BackgammonEnv(), BackgammonEnv()
        a.reset(11)
        b.reset(11)
        for _ in range(50):
            acts = a.legal_actions()
            self.assertEqual(acts, b.legal_actions())
            ra = a.step(acts[0])
            rb = b.step(acts[0])
            self.assertTrue(np.array_equal(ra[0], rb[0]))
            if ra[2]:
                break


class PolicyTest(unittest.TestCase):
    def test_heuristic_prefers_the_race(self):
        far = Position([0] * 24, off=0)
        better = Position([0] * 23 + [0], off=0)
        self.assertLess(heuristic_score(Position([0] * 5 + [2] + [0] * 18 + [-2], off=0)),
                        heuristic_score(Position([0] * 5 + [2] + [0] * 18 + [-2], off=3)) + 1e-9)


class QAgentMaskTest(unittest.TestCase):
    def test_greedy_action_is_always_legal(self):
        agent = LinearQAgent(seed=1)
        env = BackgammonEnv(seed=12)
        rng = np.random.RandomState(3)
        o = env.reset(12)
        for _ in range(100):
            a = int(agent.greedy_actions(o[None])[0])
            self.assertIn(a, env.legal_actions())
            o, _, done, _, _ = env.step(int(rng.choice(env.legal_actions())))
            if done:
                break


if __name__ == "__main__":
    unittest.main()
