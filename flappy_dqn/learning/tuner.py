import json
import os
import random
import time
from typing import Callable, Dict, List, Optional

from learning.config import TrainConfig
from learning.q_agent import QAgent
from learning.trainer import Trainer


class HyperparameterTuner:
    """Random hyper-parameter search: many short training runs, best one wins."""

    def __init__(self, agent_factory: Callable[[TrainConfig], QAgent], trials: int = 8,
                 trial_steps: int = 150_000, eval_episodes: int = 10, num_envs: int = 8,
                 out_dir: str = "runs/tune", seed: int = 0, base: Optional[TrainConfig] = None):
        self.agent_factory = agent_factory
        self.trials = trials
        self.trial_steps = trial_steps
        self.eval_episodes = eval_episodes
        self.num_envs = num_envs
        self.out_dir = out_dir
        self.seed = seed
        self.base = base or TrainConfig()

    # ----------------------------------------------------------- search space
    @staticmethod
    def sample_params(rng: random.Random) -> Dict:
        return {
            "lr": float(f"{10 ** rng.uniform(-4, -2.9):.2e}"),
            "gamma": rng.choice([0.97, 0.98, 0.99, 0.995]),
            "n_step": rng.choice([1, 3, 5]),
            "hidden": rng.choice([[128, 128], [256, 256], [256, 256, 128]]),
            "batch_size": rng.choice([128, 256, 512]),
            "tau": rng.choice([0.002, 0.005, 0.01]),
            "per": rng.choice([True, False]),
            "death_penalty": rng.choice([3.0, 5.0, 10.0]),
            "frame_skip": rng.choice([1, 2, 3]),
            "explore_flap_prob": rng.choice([0.05, 0.1, 0.2]),
            "utd": rng.choice([0.25, 0.5]),
        }

    def trial_config(self, index: int, params: Dict) -> TrainConfig:
        steps = self.trial_steps
        return self.base.with_changes(
            **params,
            out_dir=os.path.join(self.out_dir, f"trial_{index:02d}"),
            steps=steps, num_envs=self.num_envs, seed=self.seed + index, quiet=True,
            eval_every=max(10_000, steps // 5), eval_episodes=self.eval_episodes,
            save_every=0, log_every=max(10_000, steps // 10),
            eps_decay_steps=int(0.4 * steps),
            learning_starts=min(self.base.learning_starts, steps // 10))

    # ------------------------------------------------------------------- run
    def run(self) -> List[dict]:
        rng = random.Random(self.seed)
        os.makedirs(self.out_dir, exist_ok=True)
        results: List[dict] = []
        for index in range(self.trials):
            params = self.sample_params(rng)
            print(f"[trial {index + 1}/{self.trials}] {self.to_cli(params)}")
            cfg = self.trial_config(index, params)
            started = time.time()
            outcome = Trainer(cfg, self.agent_factory(cfg)).run()
            results.append({"best_eval": outcome.best_eval, "best_step": outcome.best_step,
                            "best_path": outcome.best_path, "params": params,
                            "minutes": round((time.time() - started) / 60, 1)})
            print(f"   -> best eval {outcome.best_eval:.1f} (step {outcome.best_step:,}, "
                  f"{results[-1]['minutes']} min)")
            results.sort(key=lambda r: r["best_eval"], reverse=True)
            with open(os.path.join(self.out_dir, "tune_results.json"), "w") as f:
                json.dump(results, f, indent=2)
        print("\nbest configuration:")
        print(f"  python main.py train {self.to_cli(results[0]['params'])} "
              f"--out-dir runs/final --steps 1000000")
        return results

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def to_cli(params: Dict) -> str:
        """Render a parameter dict as command-line flags."""
        parts = []
        for key, value in params.items():
            flag = "--" + key.replace("_", "-")
            if isinstance(value, bool):
                parts.append(flag if value else "--no-" + key.replace("_", "-"))
            elif isinstance(value, list):
                parts.append(flag + " " + " ".join(str(v) for v in value))
            elif isinstance(value, float):
                parts.append(f"{flag} {value:g}")
            else:
                parts.append(f"{flag} {value}")
        return " ".join(parts)
