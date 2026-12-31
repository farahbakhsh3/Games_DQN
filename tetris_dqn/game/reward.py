from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class RewardConfig:
    """Reward shaping for the RL environment (per placed piece)."""

    line_reward: float = 1.0        # x (0, 1, 3, 5, 8) for 0..4 lines cleared at once
    survive_reward: float = 0.1     # for every piece that was placed
    hole_penalty: float = 0.3       # x increase of the number of holes (a decrease is rewarded)
    bump_penalty: float = 0.02      # x increase of the bumpiness of the surface
    height_penalty: float = 0.02    # x increase of the tallest column
    invalid_penalty: float = 1.0    # an illegal action (only possible without masking)
    game_over_penalty: float = 2.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RewardConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: float(v) for k, v in data.items() if k in known})
