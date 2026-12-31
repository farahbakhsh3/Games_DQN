"""Legal-move flags are part of the observation; these helpers read them (numpy or TensorFlow)."""
from game.env import LEGAL

__all__ = ["LEGAL", "allowed_from_obs"]


def allowed_from_obs(obs, cast, reduce_max):
    """1 for legal actions, 0 otherwise. ``cast`` converts the flags to the right dtype;
    ``reduce_max`` is not needed for this game but keeps the signature shared with other games."""
    return cast(obs[..., LEGAL] > 0.5)
