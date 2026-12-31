from enum import IntEnum


class Action(IntEnum):
    """The three things the runner can do on every decision."""

    RUN = 0     # do nothing
    JUMP = 1
    DUCK = 2    # duck on the ground / fast-fall in the air

    @classmethod
    def count(cls) -> int:
        return len(cls)
