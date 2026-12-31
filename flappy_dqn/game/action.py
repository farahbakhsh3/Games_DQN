from enum import IntEnum


class Action(IntEnum):
    """The two things the bird can do on every decision."""

    NOTHING = 0
    FLAP = 1

    @classmethod
    def count(cls) -> int:
        return len(cls)
