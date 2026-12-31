import os

import numpy as np

from learning.csv_log import CsvLog


class LearningCurvePlotter:
    """Draws training / evaluation curves from the CSV logs of a run (needs matplotlib)."""

    def __init__(self, run_dir: str, train_log: str = "", eval_log: str = "", out: str = ""):
        self.train_log = train_log or os.path.join(run_dir, "train_log.csv")
        self.eval_log = eval_log or os.path.join(run_dir, "eval_log.csv")
        self.out = out or os.path.join(run_dir, "curves.png")

    def plot(self) -> str:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        train = CsvLog.read(self.train_log)
        evals = CsvLog.read(self.eval_log)
        fig, axes = plt.subplots(1, 3, figsize=(16, 4))

        scored = [r for r in train if r["avg_score"]]
        axes[0].plot([int(r["step"]) for r in scored], [float(r["avg_score"]) for r in scored])
        axes[0].set_title("training score (last 50 episodes, with exploration)")

        steps = [int(r["step"]) for r in evals]
        mean = np.array([float(r["mean"]) for r in evals])
        std = np.array([float(r["std"]) for r in evals])
        axes[1].plot(steps, mean, label="mean")
        axes[1].fill_between(steps, mean - std, mean + std, alpha=0.2)
        axes[1].plot(steps, [float(r["min"]) for r in evals], "--", label="min")
        axes[1].plot(steps, [float(r["max"]) for r in evals], "--", label="max")
        axes[1].set_title("greedy evaluation score (fixed seeds)")
        axes[1].legend()

        learned = [r for r in train if r["loss"]]
        learn_steps = [int(r["step"]) for r in learned]
        axes[2].plot(learn_steps, [float(r["loss"]) for r in learned])
        twin = axes[2].twinx()
        twin.plot(learn_steps, [float(r["q_mean"]) for r in learned], color="C1")
        axes[2].set_title("loss (blue) / mean Q (orange)")

        for axis in axes:
            axis.set_xlabel("env steps")
            axis.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(self.out, dpi=120)
        plt.close(fig)
        return self.out
