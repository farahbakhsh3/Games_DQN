import argparse
import csv
import json

from cli.base import Command


class EvaluateCommand(Command):
    """The ``test`` sub-command: measure or watch a trained agent."""

    name = "test"
    help = "evaluate / watch a trained model"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--model", required=True, help="weights file (.npz)")
        parser.add_argument("--episodes", type=int, default=20)
        parser.add_argument("--seed", type=int, default=777, help="episode i uses seed + i")
        parser.add_argument("--max-steps", type=int, default=10_000,
                            help="agent-step cap per episode (0 = never)")
        parser.add_argument("--epsilon", type=float, default=0.0,
                            help="random-action rate (robustness test)")
        parser.add_argument("--frame-skip", type=int, default=0,
                            help="override (0 = use the value from training)")
        parser.add_argument("--render", action="store_true", help="watch it play (needs pygame)")
        parser.add_argument("--fps", type=int, default=60, help="render speed in game frames/s")
        parser.add_argument("--scale", type=int, default=2, help="window scale")
        parser.add_argument("--csv", default="", help="write per-episode results here")
        parser.add_argument("--json", default="", help="write the summary here")

    def run(self, args: argparse.Namespace) -> int:
        from rl.agent import DQNAgent
        from rl.eval_summary import EvalSummary
        from rl.evaluator import Evaluator
        from rl.tf_runtime import TFRuntime

        TFRuntime.configure()
        agent, meta = DQNAgent.from_checkpoint(args.model)
        env_config = meta.env.with_frame_skip(args.frame_skip) if args.frame_skip else meta.env
        print(f"model {args.model} (trained {meta.step} steps, frame_skip {env_config.frame_skip})")

        if args.render:
            from rl.viewer import AgentViewer
            viewer = AgentViewer(agent, env_config, scale=args.scale, fps=args.fps)
            results = viewer.run(args.episodes, args.seed, args.max_steps, args.epsilon)
        else:
            results = Evaluator(env_config).evaluate(agent, args.episodes, args.seed,
                                                     args.max_steps, args.epsilon)
            for i, r in enumerate(results):
                print(f"episode {i + 1:>3} (seed {r.seed}): score {r.score:>6}  "
                      f"steps {r.steps:>6}  {'crashed' if r.crashed else 'time limit'}")
        if not results:
            return 0

        s = EvalSummary.from_results(results)
        print("-" * 64)
        print(f"score  mean {s.mean:.1f} ± {s.std:.1f} | median {s.median:.1f} | "
              f"min {s.minimum:.0f} | max {s.maximum:.0f} | p10 {s.p10:.0f}")
        print(f"mean steps {s.mean_steps:.0f} | crash rate {s.crash_rate * 100:.0f}%")
        if args.csv:
            with open(args.csv, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(results[0].to_dict().keys()))
                writer.writeheader()
                writer.writerows(r.to_dict() for r in results)
            print("per-episode results ->", args.csv)
        if args.json:
            with open(args.json, "w") as f:
                json.dump({"model": args.model, "summary": s.to_dict(),
                           "episodes": [r.to_dict() for r in results]}, f, indent=2)
            print("summary ->", args.json)
        return 0
