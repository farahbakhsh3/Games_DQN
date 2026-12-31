import random
from abc import ABC, abstractmethod
from typing import List, Optional, Sequence

import numpy as np

from learning.batch import Batch
from learning.learn_result import LearnResult
from learning.network_spec import NetworkSpec


class QAgent(ABC):
    """Interface the trainer / evaluator / viewer depend on.

    ``DQNAgent`` (TensorFlow) is the real implementation; tests use a tiny numpy one.
    """

    # Probability of each action when the epsilon-greedy policy explores (None = uniform).
    # Flappy needs few flaps; the trainer overrides this from ``--explore-flap-prob``.
    explore_probs: Optional[Sequence[float]] = (0.9, 0.1)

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
    def greedy_actions(self, obs_batch) -> np.ndarray:
        return np.argmax(self.q_values(obs_batch), axis=1)

    def act(self, obs_batch, epsilon: float, rng: random.Random) -> np.ndarray:
        """Epsilon-greedy actions, one per observation."""
        actions = self.greedy_actions(obs_batch)
        if epsilon > 0:
            for i in range(len(actions)):
                if rng.random() < epsilon:
                    actions[i] = self._random_action(rng)
        return actions

    def _random_action(self, rng: random.Random) -> int:
        if self.explore_probs is None:
            return rng.randrange(self.spec.n_actions)
        return rng.choices(range(self.spec.n_actions), weights=self.explore_probs)[0]
