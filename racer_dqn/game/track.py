import math
import random
from typing import List

from game import settings as S


def _smooth(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


class Track:
    """An endless, reproducible sequence of straights and bends.

    ``curvature(s)`` is the road's curvature at distance ``s`` (> 0 = bending to the right),
    in units of ``S.CURVE_MAX``: always in [-1, 1].  ``hill(s)`` is a gentle height profile
    used only for drawing.
    """

    def __init__(self, seed: int = 0):
        self._rng = random.Random(seed * 7919 + 13)
        self._starts: List[float] = [0.0]
        self._targets: List[float] = [0.0]            # the first stretch is straight
        self._end = self._rng.uniform(S.SEGMENT_MIN, S.SEGMENT_MAX)
        self._phase = [self._rng.uniform(0, 6.28) for _ in range(3)]

    def _extend(self, s: float) -> None:
        while self._end <= s + 1.0:
            self._starts.append(self._end)
            r = self._rng.random()
            self._targets.append(0.0 if r < 0.35 else self._rng.choice((-1, 1)) *
                                 self._rng.uniform(0.35, 1.0))
            self._end += self._rng.uniform(S.SEGMENT_MIN, S.SEGMENT_MAX)

    def curvature(self, s: float) -> float:
        s = max(s, 0.0)
        self._extend(s)
        lo, hi = 0, len(self._starts) - 1
        while lo < hi:                                # last segment starting at or before s
            mid = (lo + hi + 1) // 2
            if self._starts[mid] <= s:
                lo = mid
            else:
                hi = mid - 1
        before = self._targets[lo - 1] if lo > 0 else 0.0
        return before + (self._targets[lo] - before) * _smooth((s - self._starts[lo]) / S.TRANSITION)

    def hill(self, s: float) -> float:
        a, b, c = self._phase
        return 0.6 * math.sin(s / 170.0 + a) + 0.3 * math.sin(s / 71.0 + b) + 0.1 * math.sin(s / 29.0 + c)
