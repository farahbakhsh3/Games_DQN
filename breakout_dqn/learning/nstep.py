from collections import deque
from typing import List

from learning.transition import Transition


class NStepAccumulator:
    """Turns a stream of 1-step experiences from ONE environment into n-step transitions."""

    def __init__(self, n: int, gamma: float):
        self.n = max(1, int(n))
        self.gamma = float(gamma)
        self._window = deque()

    def reset(self) -> None:
        self._window.clear()

    def add(self, state, action, reward, next_state, terminated: bool, truncated: bool
            ) -> List[Transition]:
        """Feed one step; returns the (possibly empty) list of finished transitions.

        At the end of an episode every remaining suffix is flushed.
        """
        self._window.append((state, action, reward))
        out: List[Transition] = []
        if terminated or truncated:
            while self._window:
                out.append(self._make(next_state, terminated))
                self._window.popleft()
        elif len(self._window) == self.n:
            out.append(self._make(next_state, False))
            self._window.popleft()
        return out

    def _make(self, last_state, terminated: bool) -> Transition:
        ret = 0.0
        for i, (_, _, r) in enumerate(self._window):
            ret += (self.gamma ** i) * r
        first_state, first_action, _ = self._window[0]
        return Transition(first_state, first_action, ret, last_state,
                          1.0 if terminated else 0.0, self.gamma ** len(self._window))
