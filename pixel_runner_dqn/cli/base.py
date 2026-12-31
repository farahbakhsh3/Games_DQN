import argparse
from abc import ABC, abstractmethod


class Command(ABC):
    """One sub-command of ``main.py``.

    Heavy imports (TensorFlow, pygame) must happen inside ``run`` so that ``--help`` and the
    other sub-commands stay fast and work without those packages installed.
    """

    name: str = ""
    help: str = ""

    @abstractmethod
    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Declare this command's command-line options."""

    @abstractmethod
    def run(self, args: argparse.Namespace) -> int:
        """Execute the command; returns the process exit code."""
