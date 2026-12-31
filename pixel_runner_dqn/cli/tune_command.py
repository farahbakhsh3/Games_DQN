import argparse

from cli.base import Command
from rl.config import TrainConfig


class TuneCommand(Command):
    name = "tune"
    help = "random hyper-parameter search with short training runs"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--trials", type=int, default=8)
        parser.add_argument("--trial-steps", type=int, default=300_000)
        parser.add_argument("--eval-episodes", type=int, default=10)
        parser.add_argument("--num-envs", type=int, default=8)
        parser.add_argument("--out-dir", default="runs/tune")
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--threads", type=int, default=0)

    def run(self, args: argparse.Namespace) -> int:
        from rl.agent import DQNAgent
        from rl.tf_runtime import TFRuntime
        from rl.tuner import HyperparameterTuner

        TFRuntime.configure(args.threads)
        tuner = HyperparameterTuner(
            DQNAgent.from_config, trials=args.trials, trial_steps=args.trial_steps,
            eval_episodes=args.eval_episodes, num_envs=args.num_envs, out_dir=args.out_dir,
            seed=args.seed, base=TrainConfig(threads=args.threads))
        tuner.run()
        return 0
