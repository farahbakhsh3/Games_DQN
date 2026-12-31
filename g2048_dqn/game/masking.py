"""Which moves are allowed, computed from the observation alone.

The last four numbers of the observation say which moves change the board. Moves that change
nothing are forbidden (when none is legal the game is over, so everything is "allowed").

Only arithmetic, slicing and two callables are used, so the same code runs on numpy arrays
(acting, evaluation) and on TensorFlow tensors (learning targets).
"""
import numpy as np

from game import settings as S

LEGAL = slice(S.SIZE * S.SIZE * S.LEVELS, S.SIZE * S.SIZE * S.LEVELS + 4)


def allowed_from_obs(obs, cast, amax):
    """``obs`` (B, OBS_SIZE) -> float (B, 4) of 0/1."""
    legal = obs[:, LEGAL]
    return legal + (1.0 - amax(legal))


def _np_cast(boolean):
    return boolean.astype(np.float32)


def _np_amax(x):
    return x.max(axis=1, keepdims=True)


def allowed_actions(obs_batch) -> np.ndarray:
    """numpy version: (B, OBS_SIZE) -> boolean (B, 4)."""
    obs = np.asarray(obs_batch, np.float32)
    return allowed_from_obs(obs, _np_cast, _np_amax) > 0.5
