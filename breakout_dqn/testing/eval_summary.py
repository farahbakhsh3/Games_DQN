from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

from testing.episode_result import EpisodeResult


@dataclass(frozen=True)
class EvalSummary:
    """Statistics of the scores of a set of evaluation episodes."""

    mean: float
    std: float
    minimum: float
    maximum: float
    median: float
    p10: float                  # 10th percentile: how bad the bad games are
    mean_steps: float
    crash_rate: float
    mean_bricks: float
    rate_wall: float                # fraction of games that cleared >= 1 wall
    rate_2walls: float

    @classmethod
    def from_results(cls, results: Sequence[EpisodeResult]) -> "EvalSummary":
        scores = np.array([r.score for r in results], np.float64)
        return cls(mean=float(scores.mean()), std=float(scores.std()),
                   minimum=float(scores.min()), maximum=float(scores.max()),
                   median=float(np.median(scores)), p10=float(np.percentile(scores, 10)),
                   mean_steps=float(np.mean([r.steps for r in results])),
                   crash_rate=float(np.mean([r.crashed for r in results])),
                   mean_bricks=float(np.mean([r.bricks for r in results])),
                   rate_wall=float(np.mean([r.walls >= 1 for r in results])),
                   rate_2walls=float(np.mean([r.walls >= 2 for r in results])))

    def metric(self, name: str) -> float:
        """Look up a ranking metric by its CLI name: mean | median | p10 | min."""
        return getattr(self, {"min": "minimum", "max": "maximum"}.get(name, name))

    def to_dict(self) -> dict:
        return asdict(self)
