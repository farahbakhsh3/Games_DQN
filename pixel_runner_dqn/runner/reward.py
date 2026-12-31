from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class RewardConfig:
    """Reward shaping for the RL environment."""

    alive_reward: float = 0.1       # per game frame survived
    pass_reward: float = 1.0        # per obstacle cleared
    death_penalty: float = 5.0      # subtracted on a crash
    jump_penalty: float = 0.02      # per jump (discourages pointless jumping)

    def frame_reward(self, obstacles_passed: int) -> float:
        return self.alive_reward + self.pass_reward * obstacles_passed

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RewardConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: float(v) for k, v in data.items() if k in known})
