from enum import IntEnum


class Action(IntEnum):
    """Which way all the tiles slide."""

    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3

    @classmethod
    def count(cls) -> int:
        return len(cls)
