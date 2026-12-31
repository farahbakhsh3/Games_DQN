#!/usr/bin/env python3
"""Pixel 2048 + DQN.   python main.py -h   lists the commands:

    play     play the game yourself
    train    train a DQN agent (CPU, TensorFlow)
    ntuple   train the hybrid agent: n-tuple TD learning + expectimax search (CPU, numpy only)
    test     evaluate / watch a trained model
    select   pick the best checkpoint of a run
    tune     random hyper-parameter search
    plot     learning curves

The code is split in three parts:  game/ (rules, environment, drawing),
learning/ (the DQN: network, replay buffer, trainer) and testing/ (evaluation, checkpoint
selection, watching the agent play).
"""
import argparse
import csv
import json
import os
import sys
from dataclasses import fields
from typing import List, Optional

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")      # hide TensorFlow's INFO noise

from learning.config import TrainConfig
from learning.td_trainer import NTupleConfig
from testing.selector import CheckpointSelector


class ToggleAction(argparse.Action):
    """``--flag`` / ``--no-flag`` pair (``argparse.BooleanOptionalAction`` needs Python 3.9+)."""

    def __init__(self, option_strings, dest, default=None, required=False, help=None):
        names = []
        for option in option_strings:
            names.append(option)
            if option.startswith("--"):
                names.append("--no-" + option[2:])
        super().__init__(option_strings=names, dest=dest, nargs=0, default=default,
                         required=required, help=help)

    def __call__(self, parser, namespace, values, option_string=None):
        if option_string in self.option_strings:
            setattr(namespace, self.dest, not option_string.startswith("--no-"))

    def format_usage(self):
        return " | ".join(self.option_strings)


# One line of help for every TrainConfig field (the flags themselves are generated from the
# dataclass, so the command line can never drift away from the configuration).
TRAIN_HELP = {
    "out_dir": "folder for weights, logs and config",
    "steps": "total environment steps",
    "seed": "random seed",
    "threads": "TensorFlow CPU threads (0 = TensorFlow default)",
    "num_envs": "parallel (in-process) environments",
    "resume": "continue from a last.npz / checkpoint (weights only; optimizer starts fresh)",
    "time_limit_min": "stop after N minutes (0 = off)",
    "quiet": "print nothing",
    "merge_reward": "reward x sum of the exponents of the tiles a move creates (a 16 counts 4)",
    "new_tile_bonus": "bonus when a new record tile of 64 or more appears",
    "empty_reward": "reward x fraction of empty cells after a move (0 = off)",
    "invalid_penalty": "penalty for a move that changes nothing (only possible without --action-mask)",
    "game_over_penalty": "penalty when no move is left",
    "action_mask": "only allow moves that change the board (also in the Q targets)",
    "max_episode_steps": "truncate a training episode after N agent steps (0 = never)",
    "hidden": "hidden layer sizes",
    "dueling": "dueling head (V + A)",
    "double": "Double DQN targets",
    "lr": "initial learning rate",
    "lr_final": "linear decay target (< 0 keeps lr constant)",
    "gamma": "discount factor",
    "n_step": "n-step returns",
    "batch_size": "mini-batch size",
    "utd": "gradient updates per environment step",
    "tau": "soft target update rate",
    "target_update_interval": "if > 0: hard-copy the target network every N updates instead",
    "grad_clip": "max global gradient norm (0 = off)",
    "huber_delta": "Huber loss delta",
    "buffer_size": "replay buffer size (rounded up to a power of 2)",
    "learning_starts": "environment steps before learning begins",
    "per": "prioritized experience replay",
    "per_alpha": "PER priority exponent",
    "per_beta": "PER initial importance-sampling exponent (anneals to 1)",
    "eps_start": "initial exploration rate",
    "eps_end": "final exploration rate",
    "eps_decay_steps": "steps over which epsilon decays linearly",
    "eval_every": "environment steps between evaluations",
    "eval_episodes": "games per evaluation",
    "eval_seed": "first seed of the fixed evaluation set",
    "eval_max_steps": "agent-step cap per evaluation game",
    "target_score": "stop early when the eval mean reaches this (0 = off)",
    "save_every": "checkpoint period in environment steps (0 = off)",
    "keep_last": "keep only the N newest checkpoints (0 = all)",
    "log_every": "environment steps between log lines",
}


NTUPLE_HELP = {
    "out_dir": "folder for weights and logs",
    "moves": "total moves played while learning (all parallel games together; ~150k moves/s on one CPU core)",
    "seed": "random seed",
    "num_envs": "games played in parallel (one numpy batch)",
    "alpha": "learning rate of every table entry",
    "epsilon": "probability of a random move while learning (0 = always greedy; works well here)",
    "depth": "search depth saved in the checkpoint as the default: 1 greedy, 2 or 3 expectimax",
    "eval_every": "moves between evaluations (greedy, depth 1, fast)",
    "eval_episodes": "games per evaluation",
    "eval_seed": "seed of the evaluation games",
    "eval_max_moves": "move cap per evaluation game",
    "save_every": "checkpoint period in moves (0 = off)",
    "keep_last": "keep only the N newest periodic checkpoints (0 = all; each file is ~80 MB)",
    "log_every": "moves between log lines",
    "time_limit_min": "stop after N minutes (0 = off)",
    "resume": "continue from a last.npz / checkpoint made by this command",
    "quiet": "print nothing",
}


def add_ntuple_arguments(parser: argparse.ArgumentParser) -> None:
    defaults = NTupleConfig()
    for f in fields(NTupleConfig):
        default, flag = getattr(defaults, f.name), "--" + f.name.replace("_", "-")
        help_text = NTUPLE_HELP.get(f.name, "")
        if isinstance(default, bool):
            parser.add_argument(flag, action=ToggleAction, default=default, help=help_text)
        else:
            parser.add_argument(flag, type=type(default), default=default, help=help_text)


def add_train_arguments(parser: argparse.ArgumentParser) -> None:
    defaults = TrainConfig()
    for f in fields(TrainConfig):
        default, flag = getattr(defaults, f.name), "--" + f.name.replace("_", "-")
        help_text = TRAIN_HELP.get(f.name, "")
        if isinstance(default, bool):
            parser.add_argument(flag, action=ToggleAction, default=default, help=help_text)
        elif isinstance(default, list):
            parser.add_argument(flag, type=int, nargs="+", default=default, help=help_text)
        else:
            parser.add_argument(flag, type=type(default), default=default, help=help_text)


def build_parser() -> argparse.ArgumentParser:
    fmt = argparse.ArgumentDefaultsHelpFormatter
    parser = argparse.ArgumentParser(prog="main.py", formatter_class=fmt,
                                     description="Pixel 2048: play the game, or train / test / "
                                                 "tune a DQN agent for it.")
    sub = parser.add_subparsers(dest="command", metavar="<command>", required=True)

    p = sub.add_parser("play", help="play the game yourself (arrow keys / WASD)",
                       formatter_class=fmt)
    p.add_argument("--scale", type=float, default=1.0, help="window scale")
    p.add_argument("--seed", type=int, default=None, help="fix the tile sequence (default: random)")
    p.set_defaults(func=cmd_play)

    p = sub.add_parser("train", help="train a DQN agent", formatter_class=fmt)
    add_train_arguments(p)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("ntuple", help="train the hybrid agent (n-tuple TD learning, numpy only)",
                       formatter_class=fmt)
    add_ntuple_arguments(p)
    p.set_defaults(func=cmd_ntuple)

    p = sub.add_parser("test", help="evaluate / watch a trained model", formatter_class=fmt)
    p.add_argument("--model", required=True, help="weights file (.npz)")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=777, help="game i uses seed + i")
    p.add_argument("--max-steps", type=int, default=6000,
                   help="agent-step cap per game (0 = never)")
    p.add_argument("--epsilon", type=float, default=0.0,
                   help="random-action rate (robustness test)")
    p.add_argument("--depth", type=int, default=0,
                   help="search depth for a hybrid (n-tuple) model: 1-3 (0 = as saved)")
    p.add_argument("--action-mask", action=ToggleAction, default=None,
                   help="override the training setting of the move filter (default: as trained)")
    p.add_argument("--render", action="store_true", help="watch it play (needs pygame)")
    p.add_argument("--fps", type=int, default=6, help="render speed in moves/s")
    p.add_argument("--scale", type=float, default=1.0, help="window scale")
    p.add_argument("--csv", default="", help="write per-game results here")
    p.add_argument("--json", default="", help="write the summary here")
    p.set_defaults(func=cmd_test)

    p = sub.add_parser("select", help="pick the best checkpoint of a run", formatter_class=fmt)
    p.add_argument("--dir", required=True, help="run folder containing .npz files")
    p.add_argument("--glob", default="*.npz")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=999_000,
                   help="seeds never used by the training evaluation")
    p.add_argument("--max-steps", type=int, default=6000)
    p.add_argument("--metric", choices=list(CheckpointSelector.METRICS), default="mean",
                   help="ranking criterion (p10 / min favour consistency)")
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--depth", type=int, default=0,
                   help="search depth for hybrid (n-tuple) models: 1-3 (0 = as saved)")
    p.add_argument("--output", default="best_selected.npz", help="where to copy the winner")
    p.set_defaults(func=cmd_select)

    p = sub.add_parser("tune", help="random hyper-parameter search with short runs",
                       formatter_class=fmt)
    p.add_argument("--trials", type=int, default=8)
    p.add_argument("--trial-steps", type=int, default=150_000)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--out-dir", default="runs/tune")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0)
    p.set_defaults(func=cmd_tune)

    p = sub.add_parser("plot", help="plot learning curves from the CSV logs of a run",
                       formatter_class=fmt)
    p.add_argument("--run-dir", default="runs/dqn")
    p.add_argument("--train-log", default="")
    p.add_argument("--eval-log", default="")
    p.add_argument("--out", default="", help="image path (default: <run-dir>/curves.png)")
    p.set_defaults(func=cmd_plot)
    return parser


# ------------------------------------------------------------------ commands
# TensorFlow and pygame are imported inside the commands, so `-h` and the other commands keep
# working (and stay fast) when one of them is not installed.
def cmd_play(args) -> int:
    from game.human import HumanGame
    HumanGame(scale=args.scale, seed=args.seed).run()
    return 0


def cmd_ntuple(args) -> int:
    from learning.td_trainer import NTupleTrainer
    cfg = NTupleConfig.from_namespace(args)
    try:
        cfg.validate()
    except ValueError as error:
        print(f"error: {error}")
        return 2
    NTupleTrainer(cfg).run()
    return 0


def cmd_train(args) -> int:
    cfg = TrainConfig.from_namespace(args)
    try:
        cfg.validate()                  # fail fast, before TensorFlow is even imported
    except ValueError as error:
        print(f"error: {error}")
        return 2
    from learning.agent import DQNAgent
    from learning.tf_runtime import TFRuntime
    from learning.trainer import Trainer

    TFRuntime.configure(cfg.threads)
    if not cfg.quiet:
        print(TFRuntime.describe())
    Trainer(cfg, DQNAgent.from_config(cfg)).run()
    return 0


def cmd_test(args) -> int:
    from learning.loader import load_agent
    from testing.eval_summary import EvalSummary
    from testing.evaluator import Evaluator

    agent, meta = load_agent(args.model, args.depth)
    env_config = meta.env
    if args.action_mask is not None:
        env_config = env_config.with_action_mask(args.action_mask)
    kind = f", hybrid n-tuple + expectimax depth {agent.depth}" if hasattr(agent, "depth") else ""
    print(f"model {args.model} (trained {meta.step} steps{kind})")

    if args.render:
        from testing.viewer import AgentViewer
        results = AgentViewer(agent, env_config, scale=args.scale, fps=args.fps).run(
            args.episodes, args.seed, args.max_steps, args.epsilon)
    else:
        results = Evaluator(env_config).evaluate(agent, args.episodes, args.seed, args.max_steps,
                                                 args.epsilon)
        for i, r in enumerate(results):
            print(f"game {i + 1:>3} (seed {r.seed}): score {r.score:>6}  max tile {r.max_tile:>5}  "
                  f"moves {r.steps:>5}  {'game over' if r.crashed else 'step limit'}")
    if not results:
        return 0

    s = EvalSummary.from_results(results)
    print("-" * 64)
    print(f"score  mean {s.mean:.1f} ± {s.std:.1f} | median {s.median:.1f} | "
          f"min {s.minimum:.0f} | max {s.maximum:.0f} | p10 {s.p10:.0f}")
    print(f"mean max tile {s.mean_max_tile:.0f} | 512+ {s.rate_512 * 100:.0f}% | "
          f"1024+ {s.rate_1024 * 100:.0f}% | 2048+ {s.rate_2048 * 100:.0f}% | "
          f"mean moves {s.mean_steps:.0f}")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].to_dict().keys()))
            writer.writeheader()
            writer.writerows(r.to_dict() for r in results)
        print("per-game results ->", args.csv)
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"model": args.model, "summary": s.to_dict(),
                       "games": [r.to_dict() for r in results]}, f, indent=2)
        print("summary ->", args.json)
    return 0


def cmd_select(args) -> int:
    from learning.loader import load_agent

    selector = CheckpointSelector(
        lambda path: load_agent(path, args.depth), args.dir, pattern=args.glob, episodes=args.episodes,
        seed=args.seed, max_steps=args.max_steps, metric=args.metric, top=args.top,
        output=args.output)
    try:
        selector.run()
    except FileNotFoundError as error:
        print(error)
        return 1
    return 0


def cmd_tune(args) -> int:
    from learning.agent import DQNAgent
    from learning.tf_runtime import TFRuntime
    from learning.tuner import HyperparameterTuner

    TFRuntime.configure(args.threads)
    HyperparameterTuner(
        DQNAgent.from_config, trials=args.trials, trial_steps=args.trial_steps,
        eval_episodes=args.eval_episodes, num_envs=args.num_envs, out_dir=args.out_dir,
        seed=args.seed, base=TrainConfig(threads=args.threads)).run()
    return 0


def cmd_plot(args) -> int:
    from learning.plotter import LearningCurvePlotter

    print("saved", LearningCurvePlotter(args.run_dir, args.train_log, args.eval_log,
                                        args.out).plot())
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv) or ["play"]
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except ModuleNotFoundError as error:
        if (error.name or "").split(".")[0] in ("game", "learning", "testing"):
            raise                       # a bug in this project, not a missing package
        print(f"error: the Python package '{error.name}' is not installed.\n"
              f"       install everything with:  pip install -r requirements.txt")
        return 1


if __name__ == "__main__":
    sys.exit(main())
