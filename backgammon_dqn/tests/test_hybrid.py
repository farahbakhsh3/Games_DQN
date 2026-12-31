import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import fields

import numpy as np

import main
from game.action import Action
from game.backgammon import Position, legal_moves, roll_to_dice, turn_finals, turn_outcomes
from game.env import BackgammonEnv
from game.env_config import EnvConfig
from learning.features import N_FEATURES, position_features, values_of
from learning.hybrid_agent import HybridAgent
from learning.loader import load_agent
from learning.td_trainer import TDConfig, TDTrainer, play_greedy
from learning.value_net import ValueNet
from testing.evaluator import Evaluator


class FeaturesTest(unittest.TestCase):
    def test_shape_and_scale(self):
        f = position_features([Position.start(), Position.start().flip()])
        self.assertEqual(f.shape, (2, N_FEATURES))
        self.assertTrue((f >= 0).all() and (f <= 1.0).all())
        self.assertEqual(N_FEATURES, 198)

    def test_win_is_valued_as_one(self):
        net = ValueNet(N_FEATURES, [4], seed=0)
        won = Position([0] * 24, off=15)
        self.assertEqual(float(values_of(net, [won])[0]), 1.0)

    def test_different_positions_have_different_features(self):
        a = position_features([Position.start()])[0]
        b = position_features([Position([0] * 24, off=2, opp_off=0)])[0]
        self.assertFalse(np.array_equal(a, b))


class TurnSearchTest(unittest.TestCase):
    def test_turn_finals_are_reachable_outcomes(self):
        p = Position.start()
        self.assertEqual(set(turn_finals(p, (3, 1))), set(turn_outcomes(p, (3, 1))))

    def test_outcomes_are_never_empty(self):
        rng = np.random.RandomState(0)
        p = Position.start()
        for _ in range(60):
            outs = turn_outcomes(p, roll_to_dice(int(rng.randint(1, 7)), int(rng.randint(1, 7))))
            self.assertTrue(outs)
            p = outs[int(rng.randint(len(outs)))].flip()


class AgentTest(unittest.TestCase):
    def test_best_action_is_legal(self):
        agent = HybridAgent(ValueNet(N_FEATURES, [8], seed=0))
        env = BackgammonEnv(seed=3)
        o = env.reset(3)
        for _ in range(80):
            a = agent.best_action(o)
            self.assertIn(a, env.legal_actions())
            o, _, done, _, _ = env.step(a)
            if done:
                break

    def test_q_values_mark_exactly_one_action(self):
        agent = HybridAgent(ValueNet(N_FEATURES, [8], seed=0))
        env = BackgammonEnv(seed=1)
        obs = env.reset(1)
        q = agent.q_values(obs[None])
        self.assertEqual(q.shape, (1, Action.count()))
        self.assertEqual(int((q > 0).sum()), 1)

    def test_agent_plays_through_the_evaluator(self):
        agent = HybridAgent(ValueNet(N_FEATURES, [8], seed=0))
        results = Evaluator(EnvConfig(opponent="random")).evaluate(agent, 3, 5, 600)
        self.assertEqual(len(results), 3)
        self.assertTrue(all(r.steps > 0 for r in results))

    def test_weights_round_trip(self):
        a = HybridAgent(ValueNet(N_FEATURES, [8], seed=3))
        b = HybridAgent(ValueNet(N_FEATURES, [8], seed=4))
        b.set_weights(a.get_weights())
        x = np.random.RandomState(0).randn(5, N_FEATURES).astype(np.float32)
        np.testing.assert_allclose(a.net.value(x), b.net.value(x), rtol=1e-5)


class TrainerTest(unittest.TestCase):
    def small(self, d, **kw):
        base = dict(out_dir=d, games=60, eval_every=30, eval_games=4, log_every=30, warmup_games=5,
                    batch_size=32, buffer_size=2000, updates_per_game=2, hidden=[8], quiet=True,
                    eps_decay_games=30)
        base.update(kw)
        return TDConfig(**base)

    def test_short_run_writes_loadable_checkpoints_and_logs(self):
        with tempfile.TemporaryDirectory() as d:
            result = TDTrainer(self.small(d)).run()
            self.assertEqual(result["games"], 60)
            for name in ("best.npz", "last.npz", "train_log.csv", "eval_log.csv"):
                self.assertTrue(os.path.exists(os.path.join(d, name)), name)
            agent, meta = load_agent(os.path.join(d, "best.npz"))
            self.assertIsInstance(agent, HybridAgent)
            self.assertEqual(meta.extra["algo"], "td_backgammon")

    def test_resume_continues_the_game_counter(self):
        with tempfile.TemporaryDirectory() as d:
            TDTrainer(self.small(d)).run()
            t = TDTrainer(self.small(d, games=80, resume=os.path.join(d, "last.npz"), out_dir=d + "/b"))
            self.assertEqual(t.games, 60)
            t.train_log.close()
            t.eval_log.close()

    def test_invalid_config_is_rejected(self):
        for bad in (dict(games=0), dict(lr=-1.0), dict(hidden=[]), dict(eval_opponent="grandmaster")):
            with self.assertRaises(ValueError):
                TDConfig(**bad).validate()

    def test_greedy_play_is_deterministic(self):
        net = ValueNet(N_FEATURES, [8], seed=0)
        a = play_greedy(HybridAgent(net), 2, 7, "heuristic", 400)
        b = play_greedy(HybridAgent(net), 2, 7, "heuristic", 400)
        self.assertEqual([r.steps for r in a], [r.steps for r in b])


class CliTest(unittest.TestCase):
    def test_every_td_field_has_help(self):
        for f in fields(TDConfig):
            self.assertIn(f.name, main.TD_HELP, f.name)

    def test_td_then_test_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            argv = ["td", "--out-dir", d, "--games", "40", "--warmup-games", "3", "--hidden", "8",
                    "--batch-size", "32", "--eval-every", "20", "--log-every", "20", "--eval-games", "3",
                    "--quiet"]
            self.assertEqual(main.main(argv), 0)
            out = io.StringIO()
            with redirect_stdout(out):
                code = main.main(["test", "--model", os.path.join(d, "best.npz"), "--episodes", "2",
                                  "--max-steps", "600"])
            self.assertEqual(code, 0)
            self.assertIn("win rate", out.getvalue())

    def test_bad_values_exit_with_2(self):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main.main(["td", "--games", "0"]), 2)
            self.assertEqual(main.main(["test", "--model", "nope.npz"]), 2)


if __name__ == "__main__":
    unittest.main()
