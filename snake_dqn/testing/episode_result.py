from dataclasses import asdict, dataclass


@dataclass
class EpisodeResult:
    """Outcome of one evaluation episode."""

    seed: int
    score: int
    steps: int                  # agent decisions
    episode_return: float       # sum of shaped rewards
    crashed: bool               # False = reached the step limit alive

    def to_dict(self) -> dict:
        return asdict(self)
