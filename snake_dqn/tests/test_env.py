import random
import unittest

import numpy as np

from game.action import Action, Direction
from game.env import SnakeEnv
from game.env_config import EnvConfig
from game.reward import RewardConfig
from game.masking import allowed_actions
from tests.fakes import LinearQAgent, ObservationBot, play_with_bot
from tests.test_game import world as make_world


def env_with(w, config=None, **kw):
    env = SnakeEnv(config or EnvConfig(grid_size=w.cols), **kw)
    env.world = w
    return env


class ObservationTest(unittest.TestCase):
    def test_shape_dtype_and_range(self):
        env = SnakeEnv(seed=0)
        obs = env.reset()
        self.assertEqual((obs.shape, obs.dtype), ((SnakeEnv.OBS_SIZE,), np.float32))
        rng = np.random.default_rng(0)
        for _ in range(1500):
            obs, _, term, trunc, _ = env.step(int(rng.integers(3)))
            self.assertTrue(np.all(obs >= -1.0) and np.all(obs <= 1.0), obs)
            if term or trunc:
                obs = env.reset()

    def test_danger_and_rays_next_to_a_wall(self):
        w = make_world(body=((7, 3), (6, 3), (5, 3)), food=(7, 7))     # at the right wall
        obs = env_with(w).observe()
        self.assertEqual(list(obs[0:3]), [1.0, 0.0, 0.0])              # straight blocked
        self.assertAlmostEqual(obs[3], 1 / 8)                           # wall is 1 cell away
        self.assertAlmostEqual(obs[4], 4 / 8)                           # up: 3 free + wall
        self.assertAlmostEqual(obs[5], 5 / 8)                           # down: 4 free + wall

    def test_danger_from_own_body(self):
        body = ((3, 3), (3, 4), (2, 4), (2, 3), (2, 2))
        w = make_world(body=body, direction=Direction.UP, food=(7, 7))
        obs = env_with(w).observe()
        self.assertEqual(list(obs[0:3]), [0.0, 1.0, 0.0])              # left (2,3) is body

    def test_food_offset_is_egocentric(self):
        w = make_world(food=(6, 5))                    # heading right, food 3 ahead, 2 to the right
        obs = env_with(w).observe()
        self.assertAlmostEqual(obs[6], 3 / 8)
        self.assertAlmostEqual(obs[7], 2 / 8)
        w2 = make_world(direction=Direction.LEFT, food=(6, 5))   # heading left: food is behind-left
        obs2 = env_with(w2).observe()
        self.assertAlmostEqual(obs2[6], -3 / 8)
        self.assertAlmostEqual(obs2[7], -2 / 8)

    def test_room_food_path_and_tail_after_each_move(self):
        w = make_world(food=(6, 6))                    # heading right from (3,3)
        obs = env_with(w).observe()
        for k, moves in enumerate((6, 8, 6)):          # straight, left (up), right (down)
            self.assertAlmostEqual(obs[8 + k], 1.0)                    # whole board reachable
            self.assertAlmostEqual(obs[11 + k], moves / 16, places=5)  # path length / (2 x side)
            self.assertEqual((obs[14 + k], obs[17 + k]), (1.0, 1.0))   # food and tail reachable
        self.assertEqual(list(obs[20:23]), [1.0, 1.0, 1.0])            # safe to eat after any move
        self.assertAlmostEqual(obs[23], 3 / 64)
        self.assertEqual(obs[24], 0.0)

    def test_same_policy_same_observations_on_any_board_orientation(self):
        # turning the whole situation by 90 degrees must not change what the snake sees
        a = make_world(body=((3, 3), (2, 3), (1, 3)), direction=Direction.RIGHT, food=(6, 5))
        b = make_world(body=((4, 3), (4, 2), (4, 1)), direction=Direction.DOWN, food=(2, 6))
        self.assertTrue(np.allclose(env_with(a).observe(), env_with(b).observe()))


class StepTest(unittest.TestCase):
    def test_eating_pays_the_eat_reward(self):
        w = make_world(food=(4, 3))
        env = env_with(w, EnvConfig(8, 2.0, RewardConfig(1.5, 2.0, 0.05)))
        _, reward, term, trunc, info = env.step(Action.STRAIGHT)
        self.assertEqual((reward, term, trunc, info["score"]), (1.5, False, False, 1))

    def test_death_pays_the_penalty_and_terminates(self):
        w = make_world(body=((7, 3), (6, 3), (5, 3)), food=(0, 0))
        env = env_with(w, EnvConfig(8, 2.0, RewardConfig(1.0, 3.0, 0.05)))
        _, reward, term, trunc, info = env.step(Action.STRAIGHT)
        self.assertEqual((reward, term, trunc, info["reason"]), (-3.0, True, False, "wall"))

    def test_approach_reward_is_signed(self):
        env = env_with(make_world(food=(6, 3)))        # heading right, food straight ahead
        _, toward, *_ = env.step(Action.STRAIGHT)
        env = env_with(make_world(food=(6, 3)))
        _, away, *_ = env.step(Action.LEFT)            # up: distance 3 -> 4
        self.assertAlmostEqual(toward, 0.05)
        self.assertAlmostEqual(away, -0.05)

    def test_truncation_after_max_steps(self):
        env = SnakeEnv(EnvConfig(grid_size=20, rewards=RewardConfig(1, 2, 0)), max_steps=3, seed=0)
        env.reset(seed=0)
        flags = []
        for _ in range(3):
            w = env.world
            action = Action.STRAIGHT if not w.is_blocked(
                (w.head[0] + w.direction.vector[0], w.head[1] + w.direction.vector[1])
            ) else Action.LEFT
            _, _, term, trunc, _ = env.step(action)
            flags.append((term, trunc))
        self.assertEqual(flags[-1][1], not flags[-1][0])

    def test_reset_with_a_seed_repeats_the_game(self):
        env = SnakeEnv(seed=1)
        runs = []
        for _ in range(2):
            obs = [env.reset(seed=4)]
            for i in range(30):
                obs.append(env.step(i % 3)[0])
            runs.append(obs)
        for a, b in zip(*runs):
            self.assertTrue(np.array_equal(a, b))


class LookAheadTest(unittest.TestCase):
    def test_eating_on_an_open_board_is_safe(self):
        w = make_world(food=(6, 6))
        self.assertTrue(w.safe_after_eating((4, 3)))
        self.assertTrue(w.safe_after_eating((3, 2)))

    def test_deadly_first_cell_or_unreachable_food_is_not_safe(self):
        w = make_world(food=(6, 6))
        self.assertFalse(w.safe_after_eating((2, 3)))            # own body
        self.assertFalse(w.safe_after_eating((9, 9)))            # outside the board
        body = ((2, 2), (3, 2), (4, 5), (5, 4), (0, 0), (0, 1), (0, 2), (0, 3))
        sealed = make_world(cols=6, body=body, food=(5, 5))     # body walls the corner off
        self.assertFalse(sealed.safe_after_eating((2, 3)))
        obs = env_with(sealed).observe()
        self.assertEqual(list(obs[20:23]), [0.0, 0.0, 0.0])      # no safe meal after any move

    def test_eating_right_now_counts(self):
        self.assertTrue(make_world(food=(4, 3)).safe_after_eating((4, 3)))


class MaskingTest(unittest.TestCase):
    def mask(self, danger, tail, area, length=0.1):
        obs = np.zeros(SnakeEnv.OBS_SIZE, np.float32)
        obs[0:3], obs[17:20], obs[8:11], obs[23] = danger, tail, area, length
        return list(allowed_actions([obs])[0])

    def test_deadly_moves_are_never_allowed_when_something_else_is(self):
        self.assertEqual(self.mask([0, 1, 0], [1, 1, 1], [.5, .5, .5]), [True, False, True])

    def test_a_move_needs_an_escape_route_or_enough_room(self):
        self.assertEqual(self.mask([0, 0, 0], [0, 1, 0], [.01, .01, .01]), [False, True, False])
        self.assertEqual(self.mask([0, 0, 0], [0, 0, 0], [.5, .01, .5]), [True, False, True])

    def test_fallbacks(self):
        self.assertEqual(self.mask([1, 0, 0], [0, 0, 0], [.01, .01, .01]), [False, True, True])
        self.assertEqual(self.mask([1, 1, 1], [0, 0, 0], [0, 0, 0]), [True, True, True])

    def test_the_agent_never_picks_a_forbidden_move(self):
        agent = LinearQAgent(seed=1)
        agent.action_masking = True
        env, rng = SnakeEnv(seed=0), random.Random(0)
        obs = env.reset()
        for _ in range(400):
            allowed = allowed_actions([obs])[0]
            for epsilon in (0.0, 1.0):
                self.assertTrue(allowed[int(agent.act([obs], epsilon, rng)[0])])
            obs, _, term, trunc, _ = env.step(int(agent.act([obs], 0.3, rng)[0]))
            if term or trunc:
                obs = env.reset()

    def test_mask_setting_is_stored_with_the_env_config(self):
        cfg = EnvConfig(9, 3.0, RewardConfig(2.0, 7.0, 0.1), action_mask=False)
        self.assertEqual(EnvConfig.from_dict(cfg.to_dict()), cfg)
        self.assertTrue(cfg.with_action_mask(True).action_mask)


class SolvabilityTest(unittest.TestCase):
    def test_a_scripted_bot_that_sees_only_the_observation_eats_a_lot(self):
        scores = [play_with_bot(SnakeEnv(seed=s), s, 3000)["score"] for s in range(10)]
        self.assertGreater(np.mean(scores), 90, scores)        # the game is fair and winnable
        self.assertGreater(max(scores), 120, scores)

    def test_going_straight_forever_scores_nothing_and_dies(self):
        result = play_with_bot(SnakeEnv(seed=0), 0, 500, bot=type("Straight", (), {
            "act": lambda s, o: 0})())
        self.assertTrue(result["terminated"])
        self.assertLessEqual(result["score"], 1)


if __name__ == "__main__":
    unittest.main()
