from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class RewardConfig:
    """Reward shaping for the RL environment."""

    merge_reward: float = 0.1       # x sum of the exponents of the tiles created by a move
    new_tile_bonus: float = 1.0     # first time a tile of 64 or more appears (x levels above 32)
    empty_reward: float = 0.5       # x fraction of empty cells after the move
    invalid_penalty: float = 1.0    # a move that changes nothing (only possible without masking)
    game_over_penalty: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RewardConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: float(v) for k, v in data.items() if k in known})
