from enum import IntEnum


class Action(IntEnum):
    """What the pilot can do on every decision."""

    NOOP = 0              # coast
    ROTATE_LEFT = 1       # counter-clockwise (nose to the left)
    MAIN = 2              # main engine: thrust along the lander's up axis
    ROTATE_RIGHT = 3      # clockwise (nose to the right)

    @classmethod
    def count(cls) -> int:
        return len(cls)
