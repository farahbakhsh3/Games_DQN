import random
from abc import ABC, abstractmethod
from typing import List, Optional, Sequence

import numpy as np


from game.env import LEGAL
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
    def _legal_flags(self, obs_batch) -> np.ndarray:
        """1 for the legal actions of each observation (the observation carries them)."""
        obs = np.asarray(obs_batch, np.float32)
        return obs[:, LEGAL] > 0.5

    def greedy_actions(self, obs_batch) -> np.ndarray:
        q = np.asarray(self.q_values(obs_batch), np.float32)
        q = np.where(self._legal_flags(obs_batch), q, -np.inf)
        return np.argmax(q, axis=1)

    def act(self, obs_batch, epsilon: float, rng: random.Random) -> np.ndarray:
        """Epsilon-greedy actions, one per observation; only legal actions are ever chosen."""
        actions = self.greedy_actions(obs_batch)
        if epsilon > 0:
            legal = self._legal_flags(obs_batch)
            for i in range(len(actions)):
                if rng.random() < epsilon:
                    actions[i] = self._random_action(rng, legal[i])
        return actions

    def _random_action(self, rng: random.Random, legal=None) -> int:
        choices = list(range(self.spec.n_actions))
        weights = (list(self.explore_probs) if self.explore_probs is not None
                   else [1.0] * len(choices))
        if legal is not None:
            weights = [w if legal[c] else 0.0 for c, w in zip(choices, weights)]
        return rng.choices(choices, weights=weights)[0]
