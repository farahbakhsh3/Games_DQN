import argparse

from cli.base import Command


class PlotCommand(Command):
    name = "plot"
    help = "plot learning curves from the CSV logs of a run"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--run-dir", default="runs/dqn")
        parser.add_argument("--train-log", default="")
        parser.add_argument("--eval-log", default="")
        parser.add_argument("--out", default="", help="image path (default: <run-dir>/curves.png)")

    def run(self, args: argparse.Namespace) -> int:
        from rl.plotter import LearningCurvePlotter

        path = LearningCurvePlotter(args.run_dir, args.train_log, args.eval_log, args.out).plot()
        print("saved", path)
        return 0
