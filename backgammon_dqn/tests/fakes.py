"""Helpers shared by the tests. Nothing here needs TensorFlow or pygame."""
import numpy as np

from game.action import Action
from game.env import OBS_SIZE
from learning.batch import Batch
from learning.learn_result import LearnResult
from learning.network_spec import NetworkSpec
from learning.q_agent import QAgent


class LinearQAgent(QAgent):
    """A numpy Q-function that is one linear layer, so trainer and CLI tests run without TensorFlow.
    It counts its learning steps and its weights are exposed as ``w``."""

    def __init__(self, spec: NetworkSpec = None, seed: int = 0):
        spec = spec or NetworkSpec(OBS_SIZE, Action.count(), [8], False)
        super().__init__(spec)
        rng = np.random.RandomState(seed)
        self.W = rng.randn(spec.obs_dim, spec.n_actions).astype(np.float32) * 0.01
        self.learn_calls = 0
        self.lr_history = []

    @property
    def w(self) -> np.ndarray:
        return self.W

    def q_values(self, obs_batch) -> np.ndarray:
        return np.asarray(obs_batch, np.float32) @ self.W

    def learn(self, batch: Batch) -> LearnResult:
        self.learn_calls += 1
        self.W = self.W + 0.0
        return LearnResult(0.0, 0.0, np.zeros(len(batch.obs), np.float32))

    def set_learning_rate(self, lr: float) -> None:
        self.lr_history.append(lr)

    def get_weights(self):
        return [self.W]

    def set_weights(self, weights):
        self.W = np.array(weights[0], np.float32)
