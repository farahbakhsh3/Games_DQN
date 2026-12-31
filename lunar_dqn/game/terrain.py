import math
import random
from typing import List, Tuple

from game import settings as S


class Terrain:
    """Random moon surface with one flat landing pad. ``height(x)`` is piecewise linear."""

    def __init__(self, heights: List[float], pad_first: int):
        self.heights = heights
        self.pad_first = pad_first                       # index of the first flat control point
        self.pad_left = pad_first * S.POINT_SPACING
        self.pad_right = (pad_first + S.PAD_POINTS - 1) * S.POINT_SPACING
        self.pad_x = (self.pad_left + self.pad_right) / 2.0
        self.pad_y = heights[pad_first]

    @classmethod
    def generate(cls, rng: random.Random) -> "Terrain":
        count = int(round(S.WIDTH / S.POINT_SPACING)) + 1
        heights, h = [], rng.uniform(S.GROUND_MIN, S.GROUND_MAX)
        for _ in range(count):                            # bounded random walk
            h = min(S.GROUND_MAX, max(S.GROUND_MIN, h + rng.uniform(-0.9, 0.9)))
            heights.append(h)
        first = rng.randint(3, count - S.PAD_POINTS - 3)
        level = rng.uniform(S.GROUND_MIN + 0.2, S.GROUND_MAX - 0.6)
        for i in range(first, first + S.PAD_POINTS):
            heights[i] = level
        return cls(heights, first)

    def height(self, x: float) -> float:
        t = min(max(x, 0.0), S.WIDTH) / S.POINT_SPACING
        i = min(int(t), len(self.heights) - 2)
        frac = t - i
        return self.heights[i] * (1.0 - frac) + self.heights[i + 1] * frac

    def on_pad(self, x: float) -> bool:
        return self.pad_left <= x <= self.pad_right

    def points(self) -> List[Tuple[float, float]]:
        return [(i * S.POINT_SPACING, h) for i, h in enumerate(self.heights)]

    def predict_impact(self, x: float, y: float, vx: float, vy: float,
                       step: float = 0.05, horizon: float = 6.0) -> Tuple[float, float, float]:
        """Where, how fast and when a lander that stops using its engines touches the ground.

        Returns ``(x, vy, time)``; time is ``horizon`` (and x, vy are the last values) if it
        would not touch down within ``horizon`` seconds.
        """
        t = 0.0
        foot = -S.FOOT_Y
        while t < horizon:
            t += step
            x += vx * step
            vy -= S.GRAVITY * step
            y += vy * step
            if y - foot <= self.height(x) or x < 0.0 or x > S.WIDTH:
                return x, vy, t
        return x, vy, horizon
