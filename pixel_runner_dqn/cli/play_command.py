import argparse

from cli.base import Command
from runner.constants import SCALE


class PlayCommand(Command):
    name = "play"
    help = "play the game yourself (SPACE/UP = jump, DOWN = duck, ESC = quit)"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--scale", type=int, default=SCALE, help="window scale")
        parser.add_argument("--seed", type=int, default=None,
                            help="fix the obstacle sequence (default: random)")

    def run(self, args: argparse.Namespace) -> int:
        from runner.game import HumanGame
        HumanGame(scale=args.scale, seed=args.seed).run()
        return 0
