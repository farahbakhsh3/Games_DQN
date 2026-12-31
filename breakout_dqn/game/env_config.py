from dataclasses import dataclass, field

from game import settings as S
from game.reward import RewardConfig


@dataclass(frozen=True)
class EnvConfig:
    """Everything that defines the RL task besides the game rules."""

    rewards: RewardConfig = field(default_factory=RewardConfig)
    lives: int = S.LIVES
    frame_skip: int = S.FRAME_SKIP      # physics steps per decision

    def to_dict(self) -> dict:
        return {"rewards": self.rewards.to_dict(), "lives": int(self.lives),
                "frame_skip": int(self.frame_skip)}

    @classmethod
    def from_dict(cls, data: dict) -> "EnvConfig":
        return cls(rewards=RewardConfig.from_dict(data.get("rewards", {})),
                   lives=int(data.get("lives", S.LIVES)),
                   frame_skip=int(data.get("frame_skip", S.FRAME_SKIP)))
