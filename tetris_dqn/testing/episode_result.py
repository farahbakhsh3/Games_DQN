from dataclasses import asdict, dataclass


@dataclass
class EpisodeResult:
    """Outcome of one evaluation episode."""

    seed: int
    score: int
    steps: int                  # agent decisions
    episode_return: float       # sum of shaped rewards
    crashed: bool               # True = game over (no move left); False = step limit
    points: int = 0             # classic Tetris score (the main score is the lines cleared)

    def to_dict(self) -> dict:
        return asdict(self)
