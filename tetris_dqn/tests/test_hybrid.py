import os
import tempfile
import unittest
from contextlib import redirect_stdout
import io

import numpy as np

import main
from game.afterstate import FEATURES
from game.env import TetrisEnv
from game.tetris import Tetris
from learning.checkpoint import Checkpoint
from learning.hybrid_agent import HybridAgent
from learning.loader import load_agent
from learning.search import SearchConfig, action_values
from learning.td_trainer import TDConfig, TDTrainer, play_games
from learning.value_net import ValueNet
from testing.evaluator import Evaluator
from game.env_config import EnvConfig


class ValueNetTest(unittest.TestCase):
    def test_learns_a_linear_function(self):
        rng = np.random.RandomState(0)
        net = ValueNet(FEATURES, [], seed=1, lr=0.02)
        w = rng.randn(FEATURES)
        x = rng.randn(256, FEATURES).astype(np.float32)
        y = (x @ w).astype(np.float32)
        first = net.train(x, y)
        for _ in range(400):
            last = net.train(x, y)
        self.assertLess(last, first * 0.1)

    def test_weights_round_trip(self):
        a = ValueNet(FEATURES, [8], seed=3)
        b = ValueNet(FEATURES, [8], weights=a.get_weights())
        x = np.random.RandomState(0).randn(5, FEATURES).astype(np.float32)
        np.testing.assert_allclose(a.value(x), b.value(x), rtol=1e-5)


class SearchTest(unittest.TestCase):
    def test_depth_values_cover_the_same_legal_actions(self):
        g = Tetris(1)
        net = ValueNet(FEATURES, [8], seed=0)
        cfg = SearchConfig()
        a1, v1 = action_values(net, cfg, g.grid > 0, g.current, g.next, 1)
        a2, v2 = action_values(net, cfg, g.grid > 0, g.current, g.next, 2)
        self.assertEqual(a1, a2)
        self.assertEqual(sorted(a1), sorted(g.legal_actions()))
        self.assertEqual(len(v1), len(v2))


class TrainerTest(unittest.TestCase):
    def small(self, d, **kw):
        base = dict(out_dir=d, pieces=3000, num_envs=4, eval_every=1500, log_every=1500,
                    eval_episodes=2, eval_max_pieces=60, quiet=True, hidden=[8])
        base.update(kw)
        return TDConfig(**base)

    def test_short_run_writes_loadable_checkpoints_and_logs(self):
        with tempfile.TemporaryDirectory() as d:
            TDTrainer(self.small(d)).run()
            for name in ("best.npz", "last.npz", "train_log.csv", "eval_log.csv"):
                self.assertTrue(os.path.exists(os.path.join(d, name)), name)
            agent, meta = load_agent(os.path.join(d, "best.npz"))
            self.assertIsInstance(agent, HybridAgent)
            self.assertEqual(agent.depth, 2)
            agent1, _ = load_agent(os.path.join(d, "best.npz"), depth=1)
            self.assertEqual(agent1.depth, 1)

    def test_loaded_agent_plays_legal_moves_through_the_evaluator(self):
        with tempfile.TemporaryDirectory() as d:
            TDTrainer(self.small(d)).run()
            agent, _ = load_agent(os.path.join(d, "last.npz"))
            results = Evaluator(EnvConfig()).evaluate(agent, 2, 5, 80, 0.0)
            self.assertEqual(len(results), 2)
            self.assertTrue(all(r.steps > 0 for r in results))
            self.assertEqual(sum(1 for r in results if r.crashed and r.steps == 0), 0)

    def test_resume_continues_the_piece_counter(self):
        with tempfile.TemporaryDirectory() as d:
            TDTrainer(self.small(d)).run()
            t = TDTrainer(self.small(d, resume=os.path.join(d, "last.npz"), out_dir=d + "/b"))
            self.assertGreaterEqual(t.pieces, 3000)
            t.train_log.close()
            t.eval_log.close()

    def test_invalid_config_is_rejected(self):
        for bad in (dict(depth=3), dict(num_envs=0), dict(gamma=0.0), dict(lr=-1.0)):
            with self.assertRaises(ValueError):
                TDConfig(**bad).validate()

    def test_play_games_is_deterministic(self):
        net = ValueNet(FEATURES, [8], seed=0)
        a = play_games(net, SearchConfig(), 2, 7, 40)
        b = play_games(net, SearchConfig(), 2, 7, 40)
        self.assertEqual([r.score for r in a], [r.score for r in b])


class CliTest(unittest.TestCase):
    def test_every_td_field_has_help(self):
        from dataclasses import fields
        for f in fields(TDConfig):
            self.assertIn(f.name, main.TD_HELP, f.name)

    def test_td_command_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            argv = ["td", "--out-dir", d, "--pieces", "1000", "--num-envs", "4", "--hidden", "8",
                    "--eval-every", "500", "--log-every", "500", "--eval-episodes", "2",
                    "--eval-max-pieces", "40", "--quiet"]
            self.assertEqual(main.main(argv), 0)
            out = io.StringIO()
            with redirect_stdout(out):
                code = main.main(["test", "--model", os.path.join(d, "best.npz"), "--episodes", "2",
                                  "--max-steps", "50", "--depth", "1"])
            self.assertEqual(code, 0)
            self.assertIn("lines  mean", out.getvalue())

    def test_bad_td_values_exit_with_2(self):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main.main(["td", "--depth", "5"]), 2)


if __name__ == "__main__":
    unittest.main()
