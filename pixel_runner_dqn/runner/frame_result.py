from typing import NamedTuple


class FrameResult(NamedTuple):
    """What happened during one game frame."""

    passed: int         # obstacles cleared this frame
    crashed: bool
