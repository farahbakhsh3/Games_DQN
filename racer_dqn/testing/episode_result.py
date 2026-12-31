from dataclasses import asdict, dataclass


@dataclass
class EpisodeResult:
    """Outcome of one evaluation episode."""

    seed: int
    score: int                  # cars overtaken (net) over the whole race
    steps: int                  # agent decisions
    episode_return: float       # sum of shaped rewards
    crashed: bool               # game over: ran out of time in a stage
    finished: bool = False      # cleared every stage
    stage: int = 1              # stage reached

    def to_dict(self) -> dict:
        return asdict(self)
