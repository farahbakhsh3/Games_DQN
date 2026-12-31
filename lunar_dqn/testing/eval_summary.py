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
    landed_rate: float

    @classmethod
    def from_results(cls, results: Sequence[EpisodeResult]) -> "EvalSummary":
        scores = np.array([r.score for r in results], np.float64)
        return cls(mean=float(scores.mean()), std=float(scores.std()),
                   minimum=float(scores.min()), maximum=float(scores.max()),
                   median=float(np.median(scores)), p10=float(np.percentile(scores, 10)),
                   mean_steps=float(np.mean([r.steps for r in results])),
                   crash_rate=float(np.mean([r.crashed for r in results])),
                   landed_rate=float(np.mean([r.landed for r in results])))

    def metric(self, name: str) -> float:
        """Look up a ranking metric by its CLI name: mean | median | p10 | min."""
        return getattr(self, {"min": "minimum", "max": "maximum"}.get(name, name))

    def to_dict(self) -> dict:
        return asdict(self)
