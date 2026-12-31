from dataclasses import dataclass, field, replace

from game.reward import RewardConfig


@dataclass(frozen=True)
class EnvConfig:
    """Everything that defines the RL task besides the game rules."""

    rewards: RewardConfig = field(default_factory=RewardConfig)
    action_mask: bool = True        # agents may only pick moves that change the board

    def with_action_mask(self, enabled: bool) -> "EnvConfig":
        return replace(self, action_mask=bool(enabled))

    def to_dict(self) -> dict:
        return {"rewards": self.rewards.to_dict(), "action_mask": bool(self.action_mask)}

    @classmethod
    def from_dict(cls, data: dict) -> "EnvConfig":
        return cls(rewards=RewardConfig.from_dict(data.get("rewards", {})),
                   action_mask=bool(data.get("action_mask", False)))
