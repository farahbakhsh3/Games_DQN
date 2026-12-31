from runner.hitbox import HitBox
from runner.obstacle_kind import ObstacleKind


class Obstacle:
    """One obstacle scrolling towards the runner."""

    HITBOX_INSET = 3

    __slots__ = ("kind", "x", "bottom", "age", "passed")

    def __init__(self, kind: ObstacleKind, x: float, bottom: int):
        self.kind = kind
        self.x = float(x)           # left edge
        self.bottom = bottom        # y of the bottom edge
        self.age = 0                # frames alive (drives the drone's wing animation)
        self.passed = False         # already counted as cleared?

    @property
    def right(self) -> int:
        return int(self.x) + self.kind.width

    def update(self, speed: float) -> None:
        self.x -= speed
        self.age += 1

    def hitbox(self) -> HitBox:
        i = self.HITBOX_INSET
        k = self.kind
        return HitBox(int(self.x) + i, self.bottom - k.height + i,
                      k.width - 2 * i, k.height - 2 * i)
