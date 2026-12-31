import argparse
import contextlib
import io
import unittest

from cli.base import Command
from cli.parser import CliParser
from rl.config import TrainConfig
from rl.tuner import HyperparameterTuner


class ParserTest(unittest.TestCase):
    def setUp(self):
        self.parser = CliParser().build()

    def parse(self, *argv):
        return self.parser.parse_args(list(argv))

    def test_every_command_is_registered(self):
        names = [c.name for c in CliParser().commands]
        self.assertEqual(names, ["play", "train", "test", "select", "tune", "plot"])

    def test_train_defaults_equal_the_config_class(self):
        self.assertEqual(TrainConfig.from_namespace(self.parse("train")), TrainConfig())

    def test_train_overrides(self):
        cfg = TrainConfig.from_namespace(self.parse(
            "train", "--hidden", "64", "64", "--lr", "1e-3", "--out-dir", "x", "--steps", "10",
            "--threads", "4", "--n-step", "5", "--quiet"))
        self.assertEqual((cfg.hidden, cfg.lr, cfg.out_dir, cfg.steps, cfg.threads,
                          cfg.n_step, cfg.quiet), ([64, 64], 1e-3, "x", 10, 4, 5, True))

    def test_on_off_switches(self):
        cfg = TrainConfig.from_namespace(self.parse("train", "--no-per", "--no-double",
                                                    "--no-dueling"))
        self.assertEqual((cfg.per, cfg.double, cfg.dueling), (False, False, False))
        cfg = TrainConfig.from_namespace(self.parse("train", "--no-per", "--per"))
        self.assertTrue(cfg.per)

    def test_other_commands(self):
        self.assertTrue(self.parse("test", "--model", "m.npz", "--render").render)
        self.assertEqual(self.parse("select", "--dir", "d", "--metric", "p10").metric, "p10")
        self.assertEqual(self.parse("tune", "--trials", "2").trials, 2)
        self.assertEqual(self.parse("plot").run_dir, "runs/dqn")
        self.assertEqual(self.parse("play", "--scale", "3").scale, 3)

    def test_help_works_for_every_command_without_tensorflow_or_pygame(self):
        for argv in (["-h"], *([c.name, "-h"] for c in CliParser().commands)):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as raised:
                self.parser.parse_args(argv)
            self.assertEqual(raised.exception.code, 0)
            self.assertIn("usage", out.getvalue().lower())

    def test_bad_input_is_rejected(self):
        for argv in (["select", "--dir", "d", "--metric", "nonsense"], ["test"],
                     ["train", "--device", "gpu"], ["nope"]):      # CPU only: no --device
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                self.parser.parse_args(argv)
            self.assertEqual(raised.exception.code, 2)


class RunTest(unittest.TestCase):
    def test_invalid_training_config_fails_fast(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = CliParser().run(["train", "--steps", "0", "--utd", "0"])
        self.assertEqual(code, 2)
        self.assertIn("--steps must be >= 1", out.getvalue())
        self.assertIn("--utd must be > 0", out.getvalue())

    def test_no_arguments_starts_the_game(self):
        calls = []

        class Spy(Command):
            name, help = "play", "spy"

            def add_arguments(self, parser):
                pass

            def run(self, args):
                calls.append(args.command)
                return 0

        self.assertEqual(CliParser([Spy()]).run([]), 0)
        self.assertEqual(calls, ["play"])

    def test_missing_package_gives_a_friendly_message(self):
        def make(missing):
            class Broken(Command):
                name, help = "broken", "x"

                def add_arguments(self, parser):
                    pass

                def run(self, args):
                    raise ModuleNotFoundError(f"No module named {missing!r}", name=missing)
            return Broken()

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(CliParser([make("tensorflow")]).run(["broken"]), 1)
        self.assertIn("pip install -r requirements.txt", out.getvalue())
        self.assertIn("tensorflow", out.getvalue())
        with self.assertRaises(ModuleNotFoundError):            # our own bug: do not hide it
            CliParser([make("rl.something")]).run(["broken"])


class TuneFlagsTest(unittest.TestCase):
    def test_to_cli(self):
        flags = HyperparameterTuner.to_cli({"lr": 0.0003, "hidden": [256, 256], "per": False,
                                            "n_step": 3, "per_alpha": True})
        self.assertEqual(flags, "--lr 0.0003 --hidden 256 256 --no-per --n-step 3 --per-alpha")

    def test_printed_flags_parse_back_into_the_same_config(self):
        import random
        parser = CliParser().build()
        params = HyperparameterTuner.sample_params(random.Random(4))
        args = parser.parse_args(["train"] + HyperparameterTuner.to_cli(params).split())
        cfg = TrainConfig.from_namespace(args)
        for key, value in params.items():
            self.assertEqual(getattr(cfg, key), value, key)


if __name__ == "__main__":
    unittest.main()
