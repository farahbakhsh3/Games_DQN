from dataclasses import dataclass, field, replace

from game import settings as S
from game.reward import RewardConfig


@dataclass(frozen=True)
class EnvConfig:
    """Everything that defines the RL task besides the game rules."""

    grid_size: int = S.DEFAULT_GRID
    starve_factor: float = S.STARVE_FACTOR
    rewards: RewardConfig = field(default_factory=RewardConfig)
    action_mask: bool = True        # agents may only pick moves allowed by game.masking

    def with_grid(self, grid_size: int) -> "EnvConfig":
        return replace(self, grid_size=int(grid_size))

    def with_action_mask(self, enabled: bool) -> "EnvConfig":
        return replace(self, action_mask=bool(enabled))

    def to_dict(self) -> dict:
        return {"grid_size": int(self.grid_size), "starve_factor": float(self.starve_factor),
                "rewards": self.rewards.to_dict(), "action_mask": bool(self.action_mask)}

    @classmethod
    def from_dict(cls, data: dict) -> "EnvConfig":
        return cls(grid_size=int(data.get("grid_size", S.DEFAULT_GRID)),
                   starve_factor=float(data.get("starve_factor", S.STARVE_FACTOR)),
                   rewards=RewardConfig.from_dict(data.get("rewards", {})),
                   action_mask=bool(data.get("action_mask", False)))
