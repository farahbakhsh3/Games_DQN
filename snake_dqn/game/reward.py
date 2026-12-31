from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class RewardConfig:
    """Reward shaping for the RL environment."""

    eat_reward: float = 1.0         # per food eaten
    death_penalty: float = 2.0      # subtracted when the snake dies
    approach_reward: float = 0.05   # +x per step that gets closer to the food, -x if farther

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RewardConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: float(v) for k, v in data.items() if k in known})
