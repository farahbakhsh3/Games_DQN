from dataclasses import dataclass
from typing import Tuple

from game import settings as S

Rect = Tuple[float, float, float, float]       # x, y, width, height (top-left corner)


@dataclass
class Pipe:
    """A pair of pillars with a vertical opening (the "gap") between them."""

    x: float                    # left edge
    gap_center: float           # y of the middle of the opening
    passed: bool = False        # already counted in the score

    @property
    def gap_top(self) -> float:
        return self.gap_center - S.PIPE_GAP / 2

    @property
    def gap_bottom(self) -> float:
        return self.gap_center + S.PIPE_GAP / 2

    @property
    def right(self) -> float:
        return self.x + S.PIPE_WIDTH

    def top_rect(self) -> Rect:
        return (self.x, 0.0, S.PIPE_WIDTH, self.gap_top)

    def bottom_rect(self) -> Rect:
        return (self.x, self.gap_bottom, S.PIPE_WIDTH, S.GROUND_Y - self.gap_bottom)
