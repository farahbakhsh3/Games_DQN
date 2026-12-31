from typing import NamedTuple

import numpy as np


class LearnResult(NamedTuple):
    """Returned by ``QAgent.learn`` after one gradient step."""

    loss: float
    q_mean: float
    td_abs: np.ndarray         # (B,) |TD error|, used to refresh PER priorities
