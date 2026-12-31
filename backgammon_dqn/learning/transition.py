from typing import NamedTuple

import numpy as np


class Transition(NamedTuple):
    """One (possibly n-step) experience.

    ``reward`` is the discounted n-step return and ``discount`` = gamma ** n_actually_used,
    so the learning target is ``reward + discount * (1 - done) * Q_target(next_state, a*)``.
    ``done`` is 1 only for a real crash - time-limit truncation keeps it 0.
    """

    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: float
    discount: float
