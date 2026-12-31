"""Which placements are allowed, computed from the observation alone.

Observation numbers 214..253 say which of the 40 (rotation, column) placements fit. If nothing
fits the game is over, so everything is "allowed" then. Only arithmetic, slicing and two
callables are used, so the same code runs on numpy arrays and on TensorFlow tensors.
"""
import numpy as np

from game import settings as S

BOARD = S.ROWS * S.COLS                 # 200
LEGAL = slice(BOARD + 14, BOARD + 14 + S.ACTIONS)


def allowed_from_obs(obs, cast, amax):
    """``obs`` (B, OBS_SIZE) -> float (B, 40) of 0/1."""
    legal = obs[:, LEGAL]
    return legal + (1.0 - amax(legal))


def _np_cast(boolean):
    return boolean.astype(np.float32)


def _np_amax(x):
    return x.max(axis=1, keepdims=True)


def allowed_actions(obs_batch) -> np.ndarray:
    """numpy version: (B, OBS_SIZE) -> boolean (B, 40)."""
    obs = np.asarray(obs_batch, np.float32)
    return allowed_from_obs(obs, _np_cast, _np_amax) > 0.5
