import random
from abc import ABC, abstractmethod
from typing import List, Optional, Sequence

import numpy as np

from game.masking import allowed_actions

from learning.batch import Batch
from learning.learn_result import LearnResult
from learning.network_spec import NetworkSpec


class QAgent(ABC):
    """Interface the trainer / evaluator / viewer depend on.

    ``DQNAgent`` (TensorFlow) is the real implementation; tests use a tiny numpy one.
    """

    # Probability of each action when the epsilon-greedy policy explores (None = uniform).
    # (optional) fixed probability of each action when exploring; None = uniform.
    explore_probs: Optional[Sequence[float]] = None

    # When True, moves forbidden by game.masking are never chosen (greedily or randomly).
    action_masking: bool = False

    def __init__(self, spec: NetworkSpec):
        self.spec = spec

    @abstractmethod
    def q_values(self, obs_batch) -> np.ndarray:
        """(B, obs_dim) -> (B, n_actions)."""

    @abstractmethod
    def learn(self, batch: Batch) -> LearnResult:
        """One gradient step on ``batch``."""

    @abstractmethod
    def set_learning_rate(self, lr: float) -> None:
        ...

    @abstractmethod
    def get_weights(self) -> List[np.ndarray]:
        """Weights of the online network."""

    @abstractmethod
    def set_weights(self, weights: List[np.ndarray]) -> None:
        """Load weights into the online network (and reset the target network to match)."""

    # ------------------------------------------------------------- derived
    def _allowed(self, obs_batch):
        return allowed_actions(obs_batch) if self.action_masking else None

    def greedy_actions(self, obs_batch) -> np.ndarray:
        q = self.q_values(obs_batch)
        allowed = self._allowed(obs_batch)
        if allowed is not None:
            q = np.where(allowed, q, -np.inf)
        return np.argmax(q, axis=1)

    def act(self, obs_batch, epsilon: float, rng: random.Random) -> np.ndarray:
        """Epsilon-greedy actions, one per observation."""
        actions = self.greedy_actions(obs_batch)
        if epsilon > 0:
            allowed = self._allowed(obs_batch)
            for i in range(len(actions)):
                if rng.random() < epsilon:
                    actions[i] = self._random_action(rng, None if allowed is None else allowed[i])
        return actions

    def _random_action(self, rng: random.Random, allowed=None) -> int:
        choices = list(range(self.spec.n_actions))
        weights = (list(self.explore_probs) if self.explore_probs is not None
                   else [1.0] * len(choices))
        if allowed is not None:
            weights = [w if allowed[c] else 0.0 for c, w in zip(choices, weights)]
        return rng.choices(choices, weights=weights)[0]
