from dataclasses import dataclass

from runner.sprite_data import (CRATE_SIZE, DRONE_FRAMES, TALL_HEIGHT, TALL_WIDTH,
                                crate_width, size_of)


@dataclass(frozen=True)
class ObstacleKind:
    """Static description of one family of obstacles."""

    name: str
    width: int
    height: int
    flying: bool = False


CRATE_1 = ObstacleKind("crate1", crate_width(1), CRATE_SIZE)
CRATE_2 = ObstacleKind("crate2", crate_width(2), CRATE_SIZE)
CRATE_3 = ObstacleKind("crate3", crate_width(3), CRATE_SIZE)
TALL = ObstacleKind("tall", TALL_WIDTH, TALL_HEIGHT)
DRONE = ObstacleKind("drone", *size_of(DRONE_FRAMES[0]), flying=True)

GROUND_KINDS = (CRATE_1, CRATE_2, CRATE_3, TALL)
ALL_KINDS = GROUND_KINDS + (DRONE,)
