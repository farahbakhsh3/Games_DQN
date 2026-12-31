from typing import NamedTuple

import numpy as np


class Batch(NamedTuple):
    """A mini-batch sampled from the replay buffer (all arrays have length B)."""

    obs: np.ndarray            # (B, obs_dim) float32
    act: np.ndarray            # (B,) int64
    rew: np.ndarray            # (B,) float32   n-step return
    next_obs: np.ndarray       # (B, obs_dim) float32
    done: np.ndarray           # (B,) float32
    disc: np.ndarray           # (B,) float32   gamma ** n
    weights: np.ndarray        # (B,) float32   importance-sampling weights
    idx: np.ndarray            # (B,) int64     buffer positions (for priority updates)
