from dataclasses import dataclass, field, replace

from game.reward import RewardConfig


@dataclass(frozen=True)
class EnvConfig:
    """Everything that defines the RL task besides the game rules."""

    frame_skip: int = 2             # physics frames per decision (50 fps / frame_skip Hz)
    rewards: RewardConfig = field(default_factory=RewardConfig)

    def with_frame_skip(self, frame_skip: int) -> "EnvConfig":
        return replace(self, frame_skip=int(frame_skip))

    def to_dict(self) -> dict:
        return {"frame_skip": int(self.frame_skip), "rewards": self.rewards.to_dict()}

    @classmethod
    def from_dict(cls, data: dict) -> "EnvConfig":
        return cls(frame_skip=int(data.get("frame_skip", 2)),
                   rewards=RewardConfig.from_dict(data.get("rewards", {})))
