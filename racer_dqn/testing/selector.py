import csv
import glob
import os
import shutil
from typing import Callable, List, Tuple

from learning.checkpoint_meta import CheckpointMeta
from testing.eval_summary import EvalSummary
from testing.evaluator import Evaluator
from learning.q_agent import QAgent


class CheckpointSelector:
    """Evaluates every checkpoint of a run on fresh seeds and copies the best one out.

    ``metric`` decides the ranking: ``mean`` (best average), ``median``, ``p10`` or ``min``
    (the last two prefer consistency over a lucky high score).
    """

    METRICS = ("mean", "median", "p10", "min")

    def __init__(self, loader: Callable[[str], Tuple[QAgent, CheckpointMeta]], directory: str,
                 pattern: str = "*.npz", episodes: int = 50, seed: int = 999_000,
                 max_steps: int = 10_000, metric: str = "mean", top: int = 5,
                 output: str = "best_selected.npz", frame_skip: int = 0, stage: int = 1, say=print):
        if metric not in self.METRICS:
            raise ValueError(f"metric must be one of {self.METRICS}")
        self.loader = loader
        self.directory = directory
        self.pattern = pattern
        self.episodes = episodes
        self.seed = seed
        self.max_steps = max_steps
        self.metric = metric
        self.top = top
        self.output = output
        self.frame_skip = frame_skip
        self.stage = int(stage)
        self.say = say

    def run(self) -> List[dict]:
        files = sorted(glob.glob(os.path.join(self.directory, self.pattern)))
        files = [f for f in files if not f.endswith(".tmp")
                 and os.path.basename(f) != os.path.basename(self.output)]
        if not files:
            raise FileNotFoundError(f"no checkpoints matching {self.pattern} in {self.directory}")
        self.say(f"evaluating {len(files)} checkpoints on {self.episodes} fixed episodes "
                 f"(seed {self.seed}) ...")

        rows = []
        for path in files:
            agent, meta = self.loader(path)
            env = meta.env.with_frame_skip(self.frame_skip) if self.frame_skip else meta.env
            env = env.with_start_stage(self.stage)
            results = Evaluator(env).evaluate(agent, self.episodes, self.seed, self.max_steps)
            summary = EvalSummary.from_results(results)
            rows.append({"file": path, "step": meta.step, "summary": summary})
            self.say(f"  {os.path.basename(path):<22} step {meta.step:>9,}  "
                     f"mean {summary.mean:8.1f}  median {summary.median:8.1f}  "
                     f"p10 {summary.p10:8.1f}  min {summary.minimum:7.0f}  "
                     f"stage {summary.mean_stage:4.1f}  finished {summary.finished_rate * 100:3.0f}%")

        rows.sort(key=lambda r: (r["summary"].metric(self.metric), r["summary"].median,
                                 r["summary"].mean), reverse=True)
        self.say(f"\nranking by {self.metric}")
        for rank, row in enumerate(rows[:self.top], 1):
            s = row["summary"]
            self.say(f"  {rank}. {os.path.basename(row['file']):<22} "
                     f"{self.metric} {s.metric(self.metric):.1f}  "
                     f"(mean {s.mean:.1f}, min {s.minimum:.0f})")

        best = rows[0]
        shutil.copyfile(best["file"], self.output)
        self.say(f"\nbest weights: {best['file']}  ->  copied to {self.output}")
        self._write_table(rows)
        return rows

    def _write_table(self, rows: List[dict]) -> None:
        path = os.path.join(self.directory, "select_results.csv")
        header = ["file", "step", "mean", "std", "median", "p10", "min", "max", "steps",
                  "crash_rate", "finished_rate", "mean_stage"]
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for row in rows:
                s = row["summary"]
                writer.writerow([row["file"], row["step"], s.mean, s.std, s.median, s.p10,
                                 s.minimum, s.maximum, s.mean_steps, s.crash_rate, s.finished_rate, s.mean_stage])
        self.say(f"table -> {path}")
