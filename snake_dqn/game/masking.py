"""Which moves are allowed, computed from the observation alone.

A move is *allowed* when it does not kill the snake right now and it either keeps a route to the
snake's own tail open (an endless escape) or leaves more free room than the snake is long. If
that would forbid everything, the snake may still take any move that is not deadly, and if even
those do not exist, any move.

The function only uses arithmetic, slicing and two callables, so the very same code runs on
numpy arrays (acting, evaluation) and on TensorFlow tensors (learning targets).
"""
import numpy as np

DANGER = slice(0, 3)
AREA = slice(8, 11)
TAIL_REACHABLE = slice(17, 20)
LENGTH = 23


def allowed_from_obs(obs, cast, amax):
    """``obs`` (B, OBS_SIZE) -> float (B, 3) of 0/1.

    ``cast`` turns a boolean array into float32; ``amax(x)`` is ``max(x, axis=1, keepdims=True)``.
    """
    safe = 1.0 - obs[:, DANGER]
    roomy = cast(obs[:, AREA] > obs[:, LENGTH:LENGTH + 1])
    escape = obs[:, TAIL_REACHABLE] + roomy
    allowed = safe * (cast(escape > 0.5))
    allowed = allowed + (1.0 - amax(allowed)) * safe            # nothing allowed: any non-deadly
    allowed = allowed + (1.0 - amax(allowed))                   # still nothing: anything
    return allowed


def _np_cast(boolean):
    return boolean.astype(np.float32)


def _np_amax(x):
    return x.max(axis=1, keepdims=True)


def allowed_actions(obs_batch) -> np.ndarray:
    """numpy version: (B, OBS_SIZE) -> boolean (B, 3)."""
    obs = np.asarray(obs_batch, np.float32)
    return allowed_from_obs(obs, _np_cast, _np_amax) > 0.5
