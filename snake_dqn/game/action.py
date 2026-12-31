from enum import IntEnum
from typing import Optional, Tuple


class Action(IntEnum):
    """What the snake can do on every decision, relative to where it is heading."""

    STRAIGHT = 0
    LEFT = 1
    RIGHT = 2

    @classmethod
    def count(cls) -> int:
        return len(cls)


class Direction(IntEnum):
    """Clockwise order, so +1 is a right turn and -1 a left turn."""

    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3

    @property
    def vector(self) -> Tuple[int, int]:
        return VECTORS[int(self)]


VECTORS = ((0, -1), (1, 0), (0, 1), (-1, 0))        # (dx, dy); y grows downwards
_TURN = {Action.STRAIGHT: 0, Action.LEFT: -1, Action.RIGHT: 1}


def turn(direction: int, action: int) -> Direction:
    return Direction((int(direction) + _TURN[Action(int(action))]) % 4)


def action_for(current: int, wanted: int) -> Optional[Action]:
    """The relative action that makes a snake heading ``current`` head ``wanted``
    (None when that would be a U-turn)."""
    delta = (int(wanted) - int(current)) % 4
    return {0: Action.STRAIGHT, 3: Action.LEFT, 1: Action.RIGHT}.get(delta)
