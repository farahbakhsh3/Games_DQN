import argparse

from cli.base import Command
from cli.toggle_action import ToggleAction
from rl.config import TrainConfig


class TrainCommand(Command):
    name = "train"
    help = "train a DQN agent"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        d = TrainConfig()           # every default comes from the config class
        g = parser.add_argument_group("run")
        g.add_argument("--out-dir", default=d.out_dir, help="folder for weights, logs, config")
        g.add_argument("--steps", type=int, default=d.steps, help="total environment steps")
        g.add_argument("--seed", type=int, default=d.seed)
        g.add_argument("--threads", type=int, default=d.threads,
                       help="TF CPU threads (0 = TF default)")
        g.add_argument("--num-envs", type=int, default=d.num_envs,
                       help="parallel (in-process) environments")
        g.add_argument("--resume", default=d.resume, help="continue from a last.npz / checkpoint")
        g.add_argument("--time-limit-min", type=float, default=d.time_limit_min,
                       help="stop after N minutes (0 = off)")
        g.add_argument("--quiet", action="store_true")

        e = parser.add_argument_group("environment / reward")
        e.add_argument("--frame-skip", type=int, default=d.frame_skip,
                       help="game frames per agent decision (60 fps / frame-skip)")
        e.add_argument("--alive-reward", type=float, default=d.alive_reward,
                       help="reward per frame survived")
        e.add_argument("--pass-reward", type=float, default=d.pass_reward,
                       help="bonus per obstacle cleared")
        e.add_argument("--death-penalty", type=float, default=d.death_penalty,
                       help="penalty for crashing")
        e.add_argument("--jump-penalty", type=float, default=d.jump_penalty,
                       help="cost of each jump")
        e.add_argument("--max-episode-steps", type=int, default=d.max_episode_steps,
                       help="truncate a training episode after N agent steps (0 = never)")

        m = parser.add_argument_group("model")
        m.add_argument("--hidden", type=int, nargs="+", default=d.hidden,
                       help="hidden layer sizes")
        m.add_argument("--dueling", action=ToggleAction, default=d.dueling,
                       help="dueling head (V + A)")
        m.add_argument("--double", action=ToggleAction, default=d.double,
                       help="Double DQN targets")

        o = parser.add_argument_group("optimisation")
        o.add_argument("--lr", type=float, default=d.lr)
        o.add_argument("--lr-final", type=float, default=d.lr_final,
                       help="linear decay target (< 0 keeps lr constant)")
        o.add_argument("--gamma", type=float, default=d.gamma)
        o.add_argument("--n-step", type=int, default=d.n_step, help="n-step returns")
        o.add_argument("--batch-size", type=int, default=d.batch_size)
        o.add_argument("--utd", type=float, default=d.utd,
                       help="gradient updates per environment step")
        o.add_argument("--tau", type=float, default=d.tau, help="soft target update rate")
        o.add_argument("--target-update-interval", type=int, default=d.target_update_interval,
                       help="if > 0: hard-copy the target network every N updates instead")
        o.add_argument("--grad-clip", type=float, default=d.grad_clip,
                       help="max global gradient norm (0 = off)")
        o.add_argument("--huber-delta", type=float, default=d.huber_delta)

        r = parser.add_argument_group("replay buffer")
        r.add_argument("--buffer-size", type=int, default=d.buffer_size,
                       help="rounded up to a power of 2")
        r.add_argument("--learning-starts", type=int, default=d.learning_starts,
                       help="environment steps before learning begins")
        r.add_argument("--per", action=ToggleAction, default=d.per,
                       help="prioritized experience replay")
        r.add_argument("--per-alpha", type=float, default=d.per_alpha)
        r.add_argument("--per-beta", type=float, default=d.per_beta,
                       help="initial importance-sampling exponent (anneals to 1)")

        x = parser.add_argument_group("exploration")
        x.add_argument("--eps-start", type=float, default=d.eps_start)
        x.add_argument("--eps-end", type=float, default=d.eps_end)
        x.add_argument("--eps-decay-steps", type=int, default=d.eps_decay_steps)

        v = parser.add_argument_group("evaluation / saving")
        v.add_argument("--eval-every", type=int, default=d.eval_every,
                       help="environment steps between evaluations")
        v.add_argument("--eval-episodes", type=int, default=d.eval_episodes)
        v.add_argument("--eval-seed", type=int, default=d.eval_seed,
                       help="first seed of the fixed evaluation set")
        v.add_argument("--eval-max-steps", type=int, default=d.eval_max_steps,
                       help="agent-step cap per evaluation episode")
        v.add_argument("--target-score", type=float, default=d.target_score,
                       help="stop early when the eval mean reaches this with no crashes (0 = off)")
        v.add_argument("--save-every", type=int, default=d.save_every,
                       help="checkpoint period in environment steps (0 = off)")
        v.add_argument("--keep-last", type=int, default=d.keep_last,
                       help="keep only the N newest checkpoints (0 = all)")
        v.add_argument("--log-every", type=int, default=d.log_every)

    def run(self, args: argparse.Namespace) -> int:
        cfg = TrainConfig.from_namespace(args)
        try:
            cfg.validate()              # fail fast, before TensorFlow is even imported
        except ValueError as error:
            print(f"error: {error}")
            return 2

        from rl.agent import DQNAgent
        from rl.tf_runtime import TFRuntime
        from rl.trainer import Trainer

        TFRuntime.configure(cfg.threads)
        if not cfg.quiet:
            print(TFRuntime.describe())
        Trainer(cfg, DQNAgent.from_config(cfg)).run()
        return 0
