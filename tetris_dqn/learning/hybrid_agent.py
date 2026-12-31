"""The hybrid agent: a learned board-value function + look-ahead search.

It follows the same interface as the DQN agent (``act`` / ``q_values`` on observations), so the
evaluator, the viewer and ``select`` work with it unchanged. The board and the two pieces are
read back from the observation.
"""
from typing import List

import numpy as np

from game import settings as S
from game.action import Action
from game.env import TetrisEnv
from game.pieces import KINDS
from learning.batch import Batch
from learning.learn_result import LearnResult
from learning.network_spec import NetworkSpec
from learning.q_agent import QAgent
from learning.search import SearchConfig, action_values
from learning.value_net import ValueNet
from game.afterstate import FEATURES


class HybridAgent(QAgent):
    """Value network + search of the given depth (1 or 2)."""

    def __init__(self, net: ValueNet = None, depth: int = 2, search: SearchConfig = None):
        super().__init__(NetworkSpec(TetrisEnv.OBS_SIZE, Action.count(), [], False))
        self.net = net or ValueNet(FEATURES, [32])
        self.depth = int(depth)
        self.search = search or SearchConfig()

    def q_values(self, obs_batch) -> np.ndarray:
        obs_batch = np.asarray(obs_batch, np.float32)
        out = np.full((len(obs_batch), S.ACTIONS), -1e9, np.float32)
        for i, obs in enumerate(obs_batch):
            grid = obs[:TetrisEnv.BOARD].reshape(S.ROWS, S.COLS) > 0.5
            current = KINDS[int(obs[TetrisEnv.BOARD:TetrisEnv.BOARD + 7].argmax())]
            nxt = KINDS[int(obs[TetrisEnv.BOARD + 7:TetrisEnv.BOARD + 14].argmax())]
            actions, values = action_values(self.net, self.search, grid, current, nxt, self.depth)
            for a, v in zip(actions, values):
                out[i, a] = v
        return out

    def learn(self, batch: Batch) -> LearnResult:
        raise NotImplementedError("the hybrid agent is trained with `main.py td`")

    def set_learning_rate(self, lr: float) -> None:
        self.net.lr = lr

    def get_weights(self) -> List[np.ndarray]:
        return self.net.get_weights()

    def set_weights(self, weights: List[np.ndarray]) -> None:
        self.net = ValueNet(FEATURES, self.net.sizes[1:-1], weights=weights)
