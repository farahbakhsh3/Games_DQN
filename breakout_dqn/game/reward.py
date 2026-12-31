from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class RewardConfig:
    """Reward shaping for the RL environment (summed over the physics steps of one decision)."""

    brick_reward: float = 1.0       # x brick points / 3 (a top-row brick is worth 7 points)
    wall_bonus: float = 3.0         # when the last brick of a wall is broken
    paddle_hit_reward: float = 0.1  # for catching the ball
    life_penalty: float = 2.0       # when the ball is missed
    track_penalty: float = 0.02     # x |distance to the landing point| (in paddle widths, max 3)
                                    # per decision while the ball is coming down
    time_penalty: float = 0.005     # per decision: scoring faster is better

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RewardConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: float(v) for k, v in data.items() if k in known})
