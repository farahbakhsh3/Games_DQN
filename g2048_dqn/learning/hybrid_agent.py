"""The hybrid agent: a learned n-tuple value function + expectimax search.

It follows the same interface as the DQN agent (``act`` / ``q_values`` on observations), so the
evaluator, the viewer and ``select`` work with it unchanged. The board is read back from the
observation (the one-hot cells), so nothing else is needed.
"""
from typing import List

import numpy as np

from game import settings as S
from game.env import Game2048Env
from game.action import Action
from learning.batch import Batch
from learning.expectimax import NEG, action_values
from learning.learn_result import LearnResult
from learning.network_spec import NetworkSpec
from learning.ntuple import NTupleNetwork
from learning.q_agent import QAgent


def boards_from_obs(obs_batch) -> np.ndarray:
    """(B, OBS_SIZE) -> (B, 16) uint8 tile exponents."""
    obs = np.asarray(obs_batch, np.float32)
    cells = obs[:, :S.SIZE * S.SIZE * S.LEVELS].reshape(len(obs), S.SIZE * S.SIZE, S.LEVELS)
    return cells.argmax(axis=2).astype(np.uint8)


class HybridAgent(QAgent):
    """n-tuple value function + expectimax of the given depth."""

    def __init__(self, net: NTupleNetwork = None, depth: int = 2):
        super().__init__(NetworkSpec(Game2048Env.OBS_SIZE, Action.count(), [], False))
        self.net = net or NTupleNetwork()
        self.depth = int(depth)

    def q_values(self, obs_batch) -> np.ndarray:
        values = action_values(self.net, boards_from_obs(obs_batch), self.depth)
        return np.where(values > NEG / 2, values, -1e9).astype(np.float32)

    def learn(self, batch: Batch) -> LearnResult:
        raise NotImplementedError("the hybrid agent is trained with `main.py ntuple`")

    def set_learning_rate(self, lr: float) -> None:
        pass

    def get_weights(self) -> List[np.ndarray]:
        return [self.net.tables]

    def set_weights(self, weights: List[np.ndarray]) -> None:
        self.net = NTupleNetwork(weights[0])
