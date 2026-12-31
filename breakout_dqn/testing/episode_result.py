from dataclasses import asdict, dataclass


@dataclass
class EpisodeResult:
    """Outcome of one evaluation episode."""

    seed: int
    score: int
    steps: int                  # agent decisions
    episode_return: float       # sum of shaped rewards
    crashed: bool               # True = all lives lost; False = step limit
    bricks: int = 0             # bricks broken
    walls: int = 0              # completed walls

    def to_dict(self) -> dict:
        return asdict(self)
