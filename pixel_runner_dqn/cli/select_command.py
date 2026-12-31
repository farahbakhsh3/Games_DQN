import argparse

from cli.base import Command
from rl.selector import CheckpointSelector


class SelectCommand(Command):
    name = "select"
    help = "pick the best checkpoint of a run"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--dir", required=True, help="run folder containing .npz files")
        parser.add_argument("--glob", default="*.npz")
        parser.add_argument("--episodes", type=int, default=50)
        parser.add_argument("--seed", type=int, default=999_000,
                            help="seeds never used by the training evaluation")
        parser.add_argument("--max-steps", type=int, default=10_000)
        parser.add_argument("--metric", choices=list(CheckpointSelector.METRICS), default="mean",
                            help="ranking criterion (p10 / min favour consistency)")
        parser.add_argument("--top", type=int, default=5)
        parser.add_argument("--output", default="best_selected.npz",
                            help="where to copy the winner")
        parser.add_argument("--frame-skip", type=int, default=0)

    def run(self, args: argparse.Namespace) -> int:
        from rl.agent import DQNAgent
        from rl.tf_runtime import TFRuntime

        TFRuntime.configure()
        selector = CheckpointSelector(
            DQNAgent.from_checkpoint, args.dir, pattern=args.glob, episodes=args.episodes,
            seed=args.seed, max_steps=args.max_steps, metric=args.metric, top=args.top,
            output=args.output, frame_skip=args.frame_skip)
        try:
            selector.run()
        except FileNotFoundError as error:
            print(error)
            return 1
        return 0
