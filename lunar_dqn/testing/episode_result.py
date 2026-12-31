from dataclasses import asdict, dataclass


@dataclass
class EpisodeResult:
    """Outcome of one evaluation episode."""

    seed: int
    score: float                # 0 = no landing, 75..100 = landed
    steps: int                  # agent decisions
    episode_return: float       # sum of shaped rewards
    crashed: bool               # hit the ground too hard / off the pad / left the world
    landed: bool = False        # touched down safely on the pad

    def to_dict(self) -> dict:
        return asdict(self)
