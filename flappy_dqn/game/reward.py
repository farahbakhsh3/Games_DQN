from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class RewardConfig:
    """Reward shaping for the RL environment."""

    alive_reward: float = 0.1       # per game frame survived
    pass_reward: float = 1.0        # per pipe passed
    death_penalty: float = 5.0      # subtracted on a crash
    flap_penalty: float = 0.0       # per flap (> 0 discourages needless flapping)

    def frame_reward(self, pipes_passed: int) -> float:
        return self.alive_reward + self.pass_reward * pipes_passed

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RewardConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: float(v) for k, v in data.items() if k in known})
