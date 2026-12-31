import argparse
import sys
from typing import List, Optional

from cli.base import Command
from cli.evaluate_command import EvaluateCommand
from cli.play_command import PlayCommand
from cli.plot_command import PlotCommand
from cli.select_command import SelectCommand
from cli.train_command import TrainCommand
from cli.tune_command import TuneCommand


class CliParser:
    """Builds the ``main.py`` argument parser from the registered commands and dispatches."""

    DESCRIPTION = "Pixel Runner: play the game, or train / test / tune a DQN agent for it."
    DEFAULT_COMMAND = "play"                    # used when main.py is started without arguments
    PROJECT_PACKAGES = ("cli", "rl", "runner")

    def __init__(self, commands: Optional[List[Command]] = None):
        self.commands = commands or [PlayCommand(), TrainCommand(), EvaluateCommand(),
                                     SelectCommand(), TuneCommand(), PlotCommand()]

    def build(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            prog="main.py", description=self.DESCRIPTION,
            formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        sub = parser.add_subparsers(dest="command", metavar="<command>", required=True)
        for command in self.commands:
            p = sub.add_parser(command.name, help=command.help,
                               formatter_class=argparse.ArgumentDefaultsHelpFormatter)
            command.add_arguments(p)
            p.set_defaults(command_obj=command)
        return parser

    def run(self, argv: Optional[List[str]] = None) -> int:
        argv = list(sys.argv[1:] if argv is None else argv)
        if not argv:
            argv = [self.DEFAULT_COMMAND]
        args = self.build().parse_args(argv)
        try:
            return int(args.command_obj.run(args) or 0)
        except ModuleNotFoundError as error:
            if (error.name or "").split(".")[0] in self.PROJECT_PACKAGES:
                raise                           # a bug in this project, not a missing package
            print(f"error: the Python package '{error.name}' is not installed.\n"
                  f"       install everything with:  pip install -r requirements.txt")
            return 1
