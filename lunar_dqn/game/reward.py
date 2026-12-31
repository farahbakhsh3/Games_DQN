from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class RewardConfig:
    """Reward shaping. Each frame pays the *change* of a potential

        -(dist_weight * distance + speed_weight * speed + angle_weight * |tilt|)

    (distance to the touchdown point / 10, speed / 5), so getting closer, slower and straighter
    is rewarded and the total shaping of a flight does not depend on how it got there."""

    dist_weight: float = 10.0
    speed_weight: float = 5.0
    angle_weight: float = 3.0
    time_penalty: float = 0.01      # per physics frame: hovering forever must not pay
    main_fuel: float = 0.03         # per frame of main engine
    side_fuel: float = 0.003        # per frame of a rotation thruster
    land_reward: float = 10.0
    crash_penalty: float = 10.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RewardConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: float(v) for k, v in data.items() if k in known})
