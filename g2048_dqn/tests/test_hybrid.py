"""The hybrid agent: vectorised moves, n-tuple network, expectimax, TD trainer, loading."""
import os
import random
import tempfile
import unittest
from dataclasses import fields

import numpy as np

import main
from game.board import Board
from game.env import Game2048Env
from game.env_config import EnvConfig
from game.vector import ROW_NEW, legal, new_boards, slide, spawn
from learning.expectimax import NEG, action_values
from learning.hybrid_agent import HybridAgent, boards_from_obs
from learning.loader import load_agent
from learning.ntuple import LEVELS, NTupleNetwork
from learning.td_trainer import NTupleConfig, NTupleTrainer, greedy_games
from testing.evaluator import Evaluator


def flat(board: Board) -> np.ndarray:
    return np.array([v for row in board.rows for v in row], np.uint8)


class VectorMovesTest(unittest.TestCase):
    def test_matches_the_reference_board(self):
        rng = random.Random(0)
        for seed in range(40):
            b = Board(seed)
            for _ in range(80):
                f = flat(b)[None]
                for a in range(4):
                    new, score, exps, moved = slide(f, a)
                    ref, ref_score, ref_exps = Board._apply(b.rows, a)
                    self.assertEqual(tuple(new[0]), tuple(v for r in ref for v in r))
                    self.assertEqual((int(score[0]), int(exps[0]), bool(moved[0])),
                                     (ref_score, ref_exps, ref != b.rows))
                ok = [a for a in range(4) if b.legal_moves()[a]]
                if not ok:
                    break
                b.move(rng.choice(ok))

    def test_spawn_adds_one_tile_only_where_there_is_room(self):
        rng = np.random.default_rng(1)
        boards = new_boards(50, rng)
        before = (boards > 0).sum(axis=1)
        spawn(boards, rng)
        self.assertTrue(np.all((boards > 0).sum(axis=1) == before + 1))
        full = np.tile(np.array([1, 2] * 8, np.uint8), (3, 1))
        copy = full.copy()
        spawn(full, rng)
        self.assertTrue(np.array_equal(full, copy))

    def test_legal_shape(self):
        self.assertEqual(legal(new_boards(5, np.random.default_rng(0))).shape, (5, 4))
        self.assertEqual(ROW_NEW.shape, (65536, 4))


class NTupleTest(unittest.TestCase):
    def test_value_is_sum_of_lookups_and_symmetric(self):
        net = NTupleNetwork()
        board = new_boards(1, np.random.default_rng(3))
        board[0, :6] = [1, 2, 3, 0, 4, 5]
        net.update(board, np.array([1.0]))
        v = float(net.value(board)[0])
        self.assertGreater(v, 0)
        mirrored = board.reshape(4, 4)[:, ::-1].reshape(1, 16).copy()
        self.assertAlmostEqual(float(net.value(mirrored)[0]), v, places=4)      # symmetry sharing

    def test_update_moves_value_towards_target(self):
        net = NTupleNetwork()
        board = new_boards(1, np.random.default_rng(4))
        for _ in range(50):
            err = 100.0 - net.value(board)
            net.update(board, 0.0025 * err)
        self.assertGreater(float(net.value(board)[0]), 50.0)
        self.assertLess(float(net.value(board)[0]), 100.5)

    def test_big_tiles_are_clipped_not_crashing(self):
        net = NTupleNetwork()
        board = np.zeros((1, 16), np.uint8)
        board[0, 0] = 15
        self.assertEqual(net.indices(board).max() < net.tables.size, True)
        self.assertEqual(LEVELS, 13)


class ExpectimaxTest(unittest.TestCase):
    def test_illegal_moves_are_marked_and_depths_agree_on_legality(self):
        net = NTupleNetwork()
        board = np.zeros((1, 16), np.uint8)
        board[0, 0] = 1                                  # a lone tile in the top-left corner
        for depth in (1, 2, 3):
            values = action_values(net, board, depth)[0]
            self.assertLess(values[0], NEG / 2)           # up: nothing moves
            self.assertLess(values[3], NEG / 2)           # left: nothing moves
            self.assertGreater(values[1], NEG / 2)
            self.assertGreater(values[2], NEG / 2)

    def test_depth_one_uses_the_score_plus_value(self):
        net = NTupleNetwork()
        board = np.zeros((1, 16), np.uint8)
        board[0, :2] = [2, 2]
        new, gained, _, _ = slide(board, 3)
        expected = gained[0] + net.value(new)[0]
        self.assertAlmostEqual(float(action_values(net, board, 1)[0, 3]), float(expected), places=3)

    def test_game_over_board_has_no_legal_value(self):
        net = NTupleNetwork()
        board = np.array([[1, 2, 1, 2, 2, 1, 2, 1, 1, 2, 1, 2, 2, 1, 2, 1]], np.uint8)
        self.assertTrue(np.all(action_values(net, board, 2) < NEG / 2))


class TrainerTest(unittest.TestCase):
    def test_short_run_learns_and_writes_files(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = NTupleConfig(out_dir=folder, moves=600_000, num_envs=64, eval_every=300_000,
                               eval_episodes=20, save_every=300_000, log_every=300_000,
                               quiet=True, depth=2)
            result = NTupleTrainer(cfg).run()
            self.assertGreaterEqual(result["moves"], 600_000)
            for name in ("best.npz", "last.npz", "train_log.csv", "eval_log.csv"):
                self.assertTrue(os.path.exists(os.path.join(folder, name)), name)
            from learning.td_trainer import Trainer
            with open(os.path.join(folder, "eval_log.csv")) as f:
                header = f.readline().strip().split(",")
            self.assertEqual(header, Trainer.EVAL_HEADER)
            # it must beat a random player's ~1100 points clearly after so few moves
            self.assertGreater(result["best"], 3000)
            agent, meta = load_agent(os.path.join(folder, "best.npz"))
            self.assertIsInstance(agent, HybridAgent)
            self.assertEqual((agent.depth, meta.extra["algo"]), (2, "ntuple"))
            self.assertEqual(load_agent(os.path.join(folder, "best.npz"), depth=1)[0].depth, 1)

    def test_resume_continues_from_the_saved_move_count(self):
        with tempfile.TemporaryDirectory() as folder:
            NTupleTrainer(NTupleConfig(out_dir=folder, moves=200_000, num_envs=32, eval_every=10**9,
                                       eval_episodes=5, save_every=0, quiet=True)).run()
            last = os.path.join(folder, "last.npz")
            trainer = NTupleTrainer(NTupleConfig(out_dir=folder, moves=300_000, num_envs=32,
                                                 eval_every=10**9, eval_episodes=5, save_every=0,
                                                 quiet=True, resume=last))
            self.assertGreaterEqual(trainer.moves, 200_000)
            self.assertGreaterEqual(float(np.abs(trainer.net.tables).sum()), 1.0)
            trainer.train_log.close()
            trainer.eval_log.close()

    def test_invalid_config_is_rejected(self):
        for bad in (dict(depth=4), dict(alpha=0.0), dict(epsilon=1.0), dict(num_envs=0)):
            with self.assertRaises(ValueError):
                NTupleConfig(**bad).validate()

    def test_greedy_games_are_reproducible(self):
        net = NTupleNetwork()
        a = greedy_games(net, 8, 5, 2000)
        b = greedy_games(net, 8, 5, 2000)
        self.assertEqual([r.score for r in a], [r.score for r in b])
        self.assertTrue(all(r.crashed for r in a))


class HybridAgentTest(unittest.TestCase):
    def test_boards_round_trip_through_the_observation(self):
        env = Game2048Env(seed=3)
        obs = env.reset(seed=3)
        for _ in range(30):
            obs, *_ = env.step(int(np.argmax(obs[256:260])))
        self.assertEqual(tuple(boards_from_obs(obs[None])[0]), tuple(flat(env.board)))

    def test_agent_only_picks_legal_moves_and_plays_through_the_evaluator(self):
        net = NTupleNetwork()
        agent = HybridAgent(net, depth=2)
        env = Game2048Env(seed=1)
        obs = env.reset(seed=1)
        for _ in range(60):
            action = int(agent.act([obs], 0.0, random.Random(0))[0])
            self.assertTrue(obs[256 + action])
            obs, _, te, tr, _ = env.step(action)
            if te or tr:
                break
        results = Evaluator(EnvConfig()).evaluate(agent, 4, 100, 400)
        self.assertEqual(len(results), 4)
        self.assertTrue(all(r.steps >= 1 for r in results))


class CliTest(unittest.TestCase):
    def test_every_ntuple_field_has_a_flag_and_help(self):
        parser = main.build_parser()
        sub = parser._subparsers._group_actions[0].choices["ntuple"]
        for f in fields(NTupleConfig):
            self.assertIn(f.name, main.NTUPLE_HELP, f.name)
            flag = "--" + f.name.replace("_", "-")
            self.assertTrue(any(flag in a.option_strings for a in sub._actions), flag)
        self.assertEqual(NTupleConfig.from_namespace(parser.parse_args(["ntuple"])), NTupleConfig())

    def test_bad_values_exit_with_2(self):
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main.main(["ntuple", "--depth", "9"]), 2)


if __name__ == "__main__":
    unittest.main()
