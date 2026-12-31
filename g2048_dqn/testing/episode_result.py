from dataclasses import asdict, dataclass


@dataclass
class EpisodeResult:
    """Outcome of one evaluation episode."""

    seed: int
    score: int
    steps: int                  # agent decisions
    episode_return: float       # sum of shaped rewards
    crashed: bool               # True = game over (no move left); False = step limit
    max_tile: int = 0           # biggest tile on the board

    def to_dict(self) -> dict:
        return asdict(self)
