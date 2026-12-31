from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class RewardConfig:
    """Reward for the agent (from its own point of view). Only the end of a game gives reward."""

    win_reward: float = 1.0          # the agent wins
    loss_penalty: float = 1.0        # the agent loses (reward = -loss_penalty)
    gammon_bonus: float = 1.0        # extra for winning a gammon (the loser has borne off nothing)
    gammon_penalty: float = 1.0      # extra loss when the agent is gammoned

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RewardConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: float(v) for k, v in data.items() if k in known})
