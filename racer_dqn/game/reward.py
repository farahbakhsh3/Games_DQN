from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class RewardConfig:
    """Reward of one decision."""

    overtake_reward: float = 1.0        # per car overtaken (net: a car passing you costs the same)
    crash_penalty: float = 1.0          # per collision / wall hit
    offroad_penalty: float = 0.05       # per decision spent on the grass
    speed_reward: float = 0.02          # x (speed / max speed) per decision
    stage_bonus: float = 3.0            # per stage cleared
    game_over_penalty: float = 5.0      # when the time of a stage runs out
    finish_bonus: float = 10.0          # for clearing the last stage

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RewardConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: float(v) for k, v in data.items() if k in known})
