from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

from testing.episode_result import EpisodeResult


@dataclass(frozen=True)
class EvalSummary:
    """Statistics of the scores of a set of evaluation games (score = 1 for a win, 0 for a loss)."""

    mean: float                 # the win rate
    std: float
    minimum: float
    maximum: float
    median: float
    p10: float
    mean_steps: float           # agent decisions per game
    crash_rate: float           # loss rate
    mean_off: float             # checkers borne off by the agent
    rate_gammon: float          # fraction of games won with a gammon

    @classmethod
    def from_results(cls, results: Sequence[EpisodeResult]) -> "EvalSummary":
        scores = np.array([r.score for r in results], np.float64)
        return cls(mean=float(scores.mean()), std=float(scores.std()),
                   minimum=float(scores.min()), maximum=float(scores.max()),
                   median=float(np.median(scores)), p10=float(np.percentile(scores, 10)),
                   mean_steps=float(np.mean([r.steps for r in results])),
                   crash_rate=float(np.mean([r.crashed for r in results])),
                   mean_off=float(np.mean([r.borne_off for r in results])),
                   rate_gammon=float(np.mean([r.gammon for r in results])))

    def metric(self, name: str) -> float:
        """Look up a ranking metric by its CLI name: mean | median | p10 | min."""
        return getattr(self, {"min": "minimum", "max": "maximum"}.get(name, name))

    def to_dict(self) -> dict:
        return asdict(self)
