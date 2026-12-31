from typing import NamedTuple


class HitBox(NamedTuple):
    """Axis-aligned rectangle (x, y = top-left corner)."""

    x: int
    y: int
    w: int
    h: int

    def intersects(self, other: "HitBox") -> bool:
        """Same semantics as ``pygame.Rect.colliderect``."""
        return (self.x < other.x + other.w and self.x + self.w > other.x
                and self.y < other.y + other.h and self.y + self.h > other.y)
