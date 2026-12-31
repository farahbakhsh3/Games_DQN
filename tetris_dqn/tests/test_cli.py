import contextlib
import io
import random
import unittest
from dataclasses import fields

import numpy as np

import main
from game.action import Action
from game.env import TetrisEnv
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
            "--threads", "4", "--n-step", "5", "--line-reward", "2", "--hole-penalty", "0",
            "--quiet"))
        self.assertEqual((cfg.hidden, cfg.lr, cfg.out_dir, cfg.steps, cfg.threads, cfg.n_step,
                          cfg.line_reward, cfg.hole_penalty, cfg.quiet),
                         ([64, 64], 1e-3, "x", 10, 4, 5, 2.0, 0.0, True))
        self.assertEqual(cfg.env_config().rewards.line_reward, 2.0)

    def test_on_off_switches(self):
        cfg = TrainConfig.from_namespace(self.parse("train", "--no-per", "--no-double",
                                                    "--no-dueling"))
        self.assertEqual((cfg.per, cfg.double, cfg.dueling), (False, False, False))
        self.assertTrue(TrainConfig.from_namespace(self.parse("train", "--no-per", "--per")).per)

    def test_other_commands(self):
        self.assertTrue(self.parse("test", "--model", "m.npz", "--render").render)
        self.assertIsNone(self.parse("test", "--model", "m.npz").action_mask)
        self.assertEqual(self.parse("select", "--dir", "d", "--metric", "p10").metric, "p10")
        self.assertEqual(self.parse("tune", "--trials", "2").trials, 2)
        self.assertEqual(self.parse("plot").run_dir, "runs/dqn")
        self.assertEqual(self.parse("play", "--scale", "2").scale, 2.0)

    def test_help_works_for_every_command_without_tensorflow_or_pygame(self):
        for argv in (["-h"], *([c, "-h"] for c in ("play", "train", "test", "select", "tune",
                                                  "plot"))):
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
    def obs(self, count):
        return np.random.default_rng(0).normal(size=(count, TetrisEnv.OBS_SIZE)).astype(np.float32)

    def test_random_actions_are_uniform_by_default(self):
        actions = LinearQAgent().act(self.obs(6000), epsilon=1.0, rng=random.Random(0))
        for a in range(Action.count()):
            self.assertTrue(0.0 <= float((actions == a).mean()) < 0.06, a)

    def test_fixed_exploration_probabilities_can_be_set(self):
        agent = LinearQAgent()
        agent.explore_probs = (0.7,) + (0.3 / 39,) * 39
        actions = agent.act(self.obs(4000), epsilon=1.0, rng=random.Random(0))
        self.assertTrue(0.65 < float((actions == 0).mean()) < 0.75)

    def test_epsilon_zero_is_purely_greedy(self):
        agent = LinearQAgent(seed=3)
        obs = self.obs(50)
        self.assertTrue((agent.act(obs, 0.0, random.Random(0)) == agent.greedy_actions(obs)).all())


if __name__ == "__main__":
    unittest.main()
