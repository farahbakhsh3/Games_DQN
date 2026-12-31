from dataclasses import dataclass, field

from game.reward import RewardConfig

OPPONENTS = ("random", "heuristic")


@dataclass(frozen=True)
class EnvConfig:
    """Everything that defines the RL task besides the rules: rewards and the opponent."""

    rewards: RewardConfig = field(default_factory=RewardConfig)
    opponent: str = "heuristic"        # "random" or "heuristic" (see game/policies.py)

    def __post_init__(self):
        if self.opponent not in OPPONENTS:
            raise ValueError(f"opponent must be one of {OPPONENTS}")

    def to_dict(self) -> dict:
        return {"rewards": self.rewards.to_dict(), "opponent": self.opponent}

    @classmethod
    def from_dict(cls, data: dict) -> "EnvConfig":
        return cls(rewards=RewardConfig.from_dict(data.get("rewards", {})),
                   opponent=str(data.get("opponent", "heuristic")))
