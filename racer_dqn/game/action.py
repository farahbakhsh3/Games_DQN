from enum import IntEnum
from typing import Tuple


class Action(IntEnum):
    """One decision = a steering command combined with a pedal command (3 x 3 = 9 actions).

    The name is ``<steering>_<pedal>``; ``decode`` gives (steer, pedal) as -1 / 0 / +1
    (steer: -1 = left, +1 = right; pedal: +1 = gas, 0 = coast, -1 = brake).
    """

    LEFT_GAS = 0
    LEFT_COAST = 1
    LEFT_BRAKE = 2
    STRAIGHT_GAS = 3
    STRAIGHT_COAST = 4
    STRAIGHT_BRAKE = 5
    RIGHT_GAS = 6
    RIGHT_COAST = 7
    RIGHT_BRAKE = 8

    @classmethod
    def count(cls) -> int:
        return len(cls)

    @classmethod
    def encode(cls, steer: int, pedal: int) -> "Action":
        return cls((steer + 1) * 3 + (1 - pedal))

    def decode(self) -> Tuple[int, int]:
        return int(self) // 3 - 1, 1 - int(self) % 3
