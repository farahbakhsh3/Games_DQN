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
    mean_max_tile: float
    rate_512: float
    rate_1024: float
    rate_2048: float

    @classmethod
    def from_results(cls, results: Sequence[EpisodeResult]) -> "EvalSummary":
        scores = np.array([r.score for r in results], np.float64)
        return cls(mean=float(scores.mean()), std=float(scores.std()),
                   minimum=float(scores.min()), maximum=float(scores.max()),
                   median=float(np.median(scores)), p10=float(np.percentile(scores, 10)),
                   mean_steps=float(np.mean([r.steps for r in results])),
                   crash_rate=float(np.mean([r.crashed for r in results])),
                   mean_max_tile=float(np.mean([r.max_tile for r in results])),
                   rate_512=float(np.mean([r.max_tile >= 512 for r in results])),
                   rate_1024=float(np.mean([r.max_tile >= 1024 for r in results])),
                   rate_2048=float(np.mean([r.max_tile >= 2048 for r in results])))

    def metric(self, name: str) -> float:
        """Look up a ranking metric by its CLI name: mean | median | p10 | min."""
        return getattr(self, {"min": "minimum", "max": "maximum"}.get(name, name))

    def to_dict(self) -> dict:
        return asdict(self)
