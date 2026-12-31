import contextlib
import io
import random
import unittest
from dataclasses import fields

import numpy as np

import main
from game.action import Action
from game.env import OBS_SIZE
from learning.config import TrainConfig
from tests.fakes import LinearQAgent


class CliTest(unittest.TestCase):
    def setUp(self):
        self.parser = main.build_parser()

    def parse(self, *argv):
        return self.parser.parse_args(list(argv))

    def test_every_train_default_equals_the_config_class(self):
        self.assertEqual(TrainConfig.from_namespace(self.parse("train")), TrainConfig())

    def test_every_config_field_has_a_flag_and_a_help_text(self):
        train = self.parser._subparsers._group_actions[0].choices["train"]
        for f in fields(TrainConfig):
            self.assertIn(f.name, main.TRAIN_HELP, f.name)
            flag = "--" + f.name.replace("_", "-")
            self.assertTrue(any(flag in a.option_strings for a in train._actions), flag)

    def test_train_overrides(self):
        cfg = TrainConfig.from_namespace(self.parse(
            "train", "--hidden", "64", "64", "--lr", "1e-3", "--out-dir", "x", "--steps", "10",
            "--threads", "4", "--n-step", "5", "--win-reward", "2", "--gammon-bonus", "0",
            "--opponent", "random", "--quiet"))
        self.assertEqual((cfg.hidden, cfg.lr, cfg.out_dir, cfg.steps, cfg.threads, cfg.n_step,
                          cfg.win_reward, cfg.gammon_bonus, cfg.opponent, cfg.quiet),
                         ([64, 64], 1e-3, "x", 10, 4, 5, 2.0, 0.0, "random", True))
        self.assertEqual(cfg.env_config().rewards.win_reward, 2.0)
        self.assertEqual(cfg.env_config().opponent, "random")

    def test_on_off_switches(self):
        cfg = TrainConfig.from_namespace(self.parse("train", "--no-per", "--no-double",
                                                    "--no-dueling"))
        self.assertEqual((cfg.per, cfg.double, cfg.dueling), (False, False, False))
        self.assertTrue(TrainConfig.from_namespace(self.parse("train", "--no-per", "--per")).per)

    def test_other_commands(self):
        self.assertTrue(self.parse("test", "--model", "m.npz", "--render").render)
        self.assertEqual(self.parse("select", "--dir", "d", "--metric", "p10").metric, "p10")
        self.assertEqual(self.parse("tune", "--trials", "2").trials, 2)
        self.assertEqual(self.parse("plot").run_dir, "runs/dqn")
        self.assertEqual(self.parse("play", "--scale", "2").scale, 2.0)

    def test_help_works_for_every_command_without_tensorflow_or_pygame(self):
        for argv in (["-h"], *([c, "-h"] for c in ("play", "train", "td", "test", "select",
                                                  "tune", "plot"))):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as raised:
                self.parser.parse_args(argv)
            self.assertEqual(raised.exception.code, 0)
            self.assertIn("usage", out.getvalue().lower())

    def test_bad_input_is_rejected(self):
        for argv in (["select", "--dir", "d", "--metric", "nonsense"], ["test"],
                     ["train", "--device", "gpu"], ["nope"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                self.parser.parse_args(argv)
            self.assertEqual(raised.exception.code, 2)

    def test_invalid_values_fail_fast_with_exit_code_2(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main.main(["train", "--hidden", "0"]), 2)
            self.assertEqual(main.main(["train", "--batch-size", "0"]), 2)


class ExplorationTest(unittest.TestCase):
    def obs(self, count, all_legal=True):
        o = np.random.default_rng(0).uniform(0, 0.4, size=(count, OBS_SIZE)).astype(np.float32)
        o[:, 80:230] = 1.0 if all_legal else 0.0
        return o

    def test_random_actions_are_uniform_by_default(self):
        actions = LinearQAgent().act(self.obs(15000), epsilon=1.0, rng=random.Random(0))
        freq = np.bincount(actions, minlength=Action.count()) / len(actions)
        self.assertTrue(np.all(np.abs(freq - 1 / Action.count()) < 0.004))

    def test_exploration_only_picks_legal_moves(self):
        obs = self.obs(3000)
        obs[:, 80:230] = 0.0
        legal_idx = [7, 42, 149]
        obs[:, [80 + i for i in legal_idx]] = 1.0
        actions = LinearQAgent().act(obs, epsilon=1.0, rng=random.Random(1))
        self.assertTrue(set(np.unique(actions).tolist()) <= set(legal_idx))

    def test_fixed_exploration_probabilities_can_be_set(self):
        agent = LinearQAgent()
        probs = [0.7] + [0.3 / (Action.count() - 1)] * (Action.count() - 1)
        agent.explore_probs = probs
        actions = agent.act(self.obs(4000), epsilon=1.0, rng=random.Random(0))
        self.assertTrue(0.65 < float((actions == 0).mean()) < 0.75)

    def test_epsilon_zero_is_purely_greedy(self):
        agent = LinearQAgent(seed=3)
        obs = self.obs(50)
        self.assertTrue((agent.act(obs, 0.0, random.Random(0)) == agent.greedy_actions(obs)).all())


if __name__ == "__main__":
    unittest.main()
