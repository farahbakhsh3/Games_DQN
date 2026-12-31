#!/usr/bin/env python3
"""Backgammon + RL agents.   python main.py -h   lists the commands:

    play     play the game yourself
    td       train the hybrid agent (aim planner + TD value learning, numpy only)
    train    train a DQN agent (CPU, TensorFlow)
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
    "out_dir": "run folder (checkpoints, logs, plots)",
    "steps": "total environment decisions (checker moves) for training",
    "seed": "random seed",
    "threads": "TensorFlow CPU threads (0 = default)",
    "num_envs": "games played in parallel",
    "resume": "continue from a checkpoint (.npz)",
    "time_limit_min": "stop after this many minutes (0 = no limit)",
    "quiet": "print nothing",
    "win_reward": "reward for winning a game",
    "loss_penalty": "penalty for losing a game",
    "gammon_bonus": "extra reward for a gammon win (the loser borne off nothing)",
    "gammon_penalty": "extra penalty when the agent is gammoned",
    "opponent": "the opponent: random or heuristic (turn-level)",
    "max_episode_steps": "decision cap per training game",
    "hidden": "hidden layer sizes of the Q-network",
    "dueling": "dueling head (value + advantage)",
    "double": "double DQN targets",
    "lr": "learning rate (Adam)",
    "lr_final": "learning rate at the end (< 0 keeps lr)",
    "gamma": "discount factor",
    "n_step": "n-step returns",
    "batch_size": "mini-batch size",
    "utd": "gradient updates per environment step",
    "tau": "soft target update rate",
    "target_update_interval": "hard target copy every N updates (0 = soft updates only)",
    "grad_clip": "global gradient-norm clip (0 = off)",
    "huber_delta": "Huber loss threshold",
    "buffer_size": "replay buffer size",
    "learning_starts": "decisions before learning starts",
    "per": "prioritised experience replay",
    "per_alpha": "PER priority exponent",
    "per_beta": "PER importance-sampling exponent (start)",
    "eps_start": "exploration rate at the start",
    "eps_end": "exploration rate at the end",
    "eps_decay_steps": "decisions over which exploration decays",
    "eval_every": "decisions between evaluations",
    "eval_episodes": "games per evaluation",
    "eval_seed": "first seed of the evaluation games",
    "eval_max_steps": "decision cap per evaluation game",
    "target_score": "stop early when the evaluation win rate reaches this (0 = off)",
    "save_every": "checkpoint period in decisions (0 = off)",
    "keep_last": "keep only the N newest periodic checkpoints (0 = all)",
    "log_every": "decisions between log lines",
}


TD_HELP = {
    "out_dir": "run folder (best.npz, last.npz, logs)",
    "games": "self-play games to learn from",
    "seed": "random seed",
    "hidden": "hidden layer sizes of the value network",
    "lr": "learning rate (Adam)",
    "eps_start": "probability of a random turn at the start (self-play)",
    "eps_end": "probability of a random turn at the end",
    "eps_decay_games": "games over which epsilon decays",
    "buffer_size": "positions kept for learning",
    "batch_size": "mini-batch size",
    "updates_per_game": "gradient steps after every game",
    "warmup_games": "games before learning starts",
    "eval_every": "games between evaluations",
    "eval_games": "games per evaluation",
    "eval_seed": "first seed of the evaluation games",
    "eval_opponent": "opponent of the evaluation games: random or heuristic",
    "save_every": "checkpoint period in games (0 = off)",
    "keep_last": "keep only the N newest periodic checkpoints (0 = all)",
    "log_every": "games between log lines",
    "time_limit_min": "stop after this many minutes (0 = no limit)",
    "resume": "continue from a td checkpoint (.npz)",
    "quiet": "print nothing",
}


def add_td_arguments(parser: argparse.ArgumentParser) -> None:
    from learning.td_trainer import TDConfig
    defaults = TDConfig()
    for f in fields(TDConfig):
        default, flag = getattr(defaults, f.name), "--" + f.name.replace("_", "-")
        help_text = TD_HELP.get(f.name, "")
        if isinstance(default, bool):
            parser.add_argument(flag, action=ToggleAction, default=default, help=help_text)
        elif isinstance(default, list):
            parser.add_argument(flag, type=int, nargs="+", default=default, help=help_text)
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
                                     description="Backgammon: play the game, or train / test / "
                                                 "tune a DQN agent for it.")
    sub = parser.add_subparsers(dest="command", metavar="<command>", required=True)

    p = sub.add_parser("play", help="play backgammon yourself (mouse)",
                       formatter_class=fmt)
    p.add_argument("--scale", type=float, default=1.0, help="window scale")
    p.add_argument("--seed", type=int, default=None, help="fix the serve angles (default: random)")
    p.set_defaults(func=cmd_play)

    p = sub.add_parser("train", help="train a DQN agent", formatter_class=fmt)
    add_train_arguments(p)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("td", help="train the hybrid agent (self-play TD learning; no TensorFlow needed)", formatter_class=fmt)
    add_td_arguments(p)
    p.set_defaults(func=cmd_td)

    p = sub.add_parser("test", help="evaluate / watch a trained model", formatter_class=fmt)
    p.add_argument("--model", required=True, help="weights file (.npz)")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=777, help="game i uses seed + i")
    p.add_argument("--max-steps", type=int, default=3000,
                   help="decision cap per game = time budget (0 = never)")
    p.add_argument("--epsilon", type=float, default=0.0,
                   help="random-action rate (robustness test)")
    p.add_argument("--render", action="store_true", help="watch it play (needs pygame)")
    p.add_argument("--fps", type=int, default=2, help="checker moves shown per second")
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
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--metric", choices=list(CheckpointSelector.METRICS), default="mean",
                   help="ranking criterion (p10 / min favour consistency)")
    p.add_argument("--top", type=int, default=5)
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


def cmd_td(args) -> int:
    from learning.td_trainer import TDConfig, TDTrainer
    cfg = TDConfig.from_namespace(args)
    try:
        cfg.validate()
        trainer = TDTrainer(cfg)
    except (ValueError, OSError) as error:
        print(f"error: {error}")
        return 2
    trainer.run()
    return 0


def cmd_test(args) -> int:
    from learning.loader import load_agent
    from testing.eval_summary import EvalSummary
    from testing.evaluator import Evaluator

    try:
        agent, meta = load_agent(args.model)
    except (OSError, ValueError) as error:
        print(f"error: {error}")
        return 2
    env_config = meta.env
    print(f"model {args.model} (trained {meta.step} steps)")

    if args.render:
        from testing.viewer import AgentViewer
        results = AgentViewer(agent, env_config, scale=args.scale, fps=args.fps).run(
            args.episodes, args.seed, args.max_steps, args.epsilon)
    else:
        results = Evaluator(env_config).evaluate(agent, args.episodes, args.seed, args.max_steps,
                                                 args.epsilon)
        for i, r in enumerate(results):
            outcome = "win" if r.score else ("loss" if r.crashed else "not finished")
            print(f"game {i + 1:>3} (seed {r.seed}): {outcome:>12}  borne off {r.borne_off:>2}  "
                  f"gammon {'yes' if r.gammon else 'no ':3}  decisions {r.steps:>4}")
    if not results:
        return 0

    s = EvalSummary.from_results(results)
    print("-" * 64)
    print(f"win rate {s.mean:.3f} | loss rate {s.crash_rate:.3f} | gammon wins {s.rate_gammon:.3f}")
    print(f"mean borne off {s.mean_off:.1f} | "
          f"mean steps {s.mean_steps:.0f}")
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
    from functools import partial
    from learning.loader import load_agent

    selector = CheckpointSelector(
        load_agent, args.dir, pattern=args.glob, episodes=args.episodes,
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
