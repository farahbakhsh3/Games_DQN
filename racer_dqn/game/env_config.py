from dataclasses import dataclass, field, replace

from game import settings as S
from game.reward import RewardConfig


@dataclass(frozen=True)
class EnvConfig:
    """Everything that defines the RL task besides the game rules."""

    frame_skip: int = 3                 # physics frames per decision (30 fps / frame_skip Hz)
    stages: int = S.DEFAULT_STAGES      # clear this many stages to finish the race
    start_stage_min: int = 1            # every episode starts at a random stage in [min, max]
    start_stage_max: int = 1
    rewards: RewardConfig = field(default_factory=RewardConfig)
    stack: int = 1                      # the agent sees the last N observations (short memory)

    def with_frame_skip(self, frame_skip: int) -> "EnvConfig":
        return replace(self, frame_skip=int(frame_skip))

    def with_start_stage(self, low: int, high: int = 0) -> "EnvConfig":
        return replace(self, start_stage_min=int(low), start_stage_max=int(high or low))

    def to_dict(self) -> dict:
        return {"frame_skip": int(self.frame_skip), "stages": int(self.stages),
                "start_stage_min": int(self.start_stage_min),
                "start_stage_max": int(self.start_stage_max), "rewards": self.rewards.to_dict(),
                "stack": int(self.stack)}

    @classmethod
    def from_dict(cls, data: dict) -> "EnvConfig":
        return cls(frame_skip=int(data.get("frame_skip", 3)),
                   stages=int(data.get("stages", S.DEFAULT_STAGES)),
                   start_stage_min=int(data.get("start_stage_min", 1)),
                   start_stage_max=int(data.get("start_stage_max", 1)),
                   rewards=RewardConfig.from_dict(data.get("rewards", {})),
                   stack=int(data.get("stack", 1)))
