#!/usr/bin/env python3
"""Entry point.   python main.py -h   lists the commands:

    play     play the game yourself
    train    train a DQN agent
    test     evaluate / watch a trained model
    select   pick the best checkpoint of a run
    tune     random hyper-parameter search
    plot     learning curves
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")     # hide TensorFlow's INFO noise

from cli.parser import CliParser


def main(argv=None) -> int:
    return CliParser().run(argv)


if __name__ == "__main__":
    sys.exit(main())
