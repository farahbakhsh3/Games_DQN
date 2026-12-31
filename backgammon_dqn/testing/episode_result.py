from dataclasses import asdict, dataclass


@dataclass
class EpisodeResult:
    """Outcome of one evaluation episode."""

    seed: int
    score: int
    steps: int                  # agent decisions
    episode_return: float       # sum of shaped rewards
    crashed: bool               # True = the agent lost the game; False = not finished (step limit)
    borne_off: int = 0          # checkers the agent borne off
    gammon: int = 0             # 1 = the agent won a gammon (the loser borne off nothing)

    def to_dict(self) -> dict:
        return asdict(self)
