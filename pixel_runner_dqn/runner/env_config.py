from dataclasses import dataclass, field, replace

from runner.reward import RewardConfig


@dataclass(frozen=True)
class EnvConfig:
    """Everything that defines the RL task besides the game rules."""

    frame_skip: int = 3             # game frames per decision (60 fps / frame_skip Hz)
    rewards: RewardConfig = field(default_factory=RewardConfig)

    def with_frame_skip(self, frame_skip: int) -> "EnvConfig":
        return replace(self, frame_skip=int(frame_skip))

    def to_dict(self) -> dict:
        return {"frame_skip": int(self.frame_skip), "rewards": self.rewards.to_dict()}

    @classmethod
    def from_dict(cls, data: dict) -> "EnvConfig":
        # Older checkpoints kept the reward numbers flat, next to ``frame_skip``.
        rewards = data["rewards"] if "rewards" in data else data
        return cls(frame_skip=int(data["frame_skip"]), rewards=RewardConfig.from_dict(rewards))
