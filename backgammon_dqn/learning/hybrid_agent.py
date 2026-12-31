"""The hybrid agent: a learned value network + a search over complete turns.

For every legal checker move it looks at the best complete turn that starts with that move
(the network judges the position reached at the end of the turn), and plays the best one.
"""
from typing import List

import numpy as np

from game import settings as S
from game.action import Action
from game.backgammon import legal_moves, turn_finals
from game.env import OBS_SIZE, position_from_obs
from learning.batch import Batch
from learning.features import values_of
from learning.learn_result import LearnResult
from learning.network_spec import NetworkSpec
from learning.q_agent import QAgent
from learning.value_net import ValueNet


class HybridAgent(QAgent):
    def __init__(self, net: ValueNet):
        super().__init__(NetworkSpec(OBS_SIZE, Action.count(), [], False))
        self.net = net

    def best_action(self, obs) -> int:
        p, rem = position_from_obs(obs)
        moves = legal_moves(p, rem)
        if not moves:
            return 0
        best_val, best_move = -1.0, None
        for src, die, q in moves:
            rest = list(rem)
            rest.remove(die)
            finals = turn_finals(q, rest)
            val = float(values_of(self.net, finals).max()) if finals else 0.0
            if val > best_val:
                best_val, best_move = val, (src, die)
        return Action.encode(*best_move)

    def q_values(self, obs_batch) -> np.ndarray:
        obs_batch = np.asarray(obs_batch, np.float32)
        q = np.zeros((len(obs_batch), Action.count()), np.float32)
        for i, o in enumerate(obs_batch):
            q[i, self.best_action(o)] = 1.0
        return q

    def learn(self, batch: Batch) -> LearnResult:
        raise NotImplementedError("the hybrid agent is trained with `main.py td`")

    def set_learning_rate(self, lr: float) -> None:
        pass

    def get_weights(self) -> List[np.ndarray]:
        return self.net.get_weights()

    def set_weights(self, weights: List[np.ndarray]) -> None:
        self.net = ValueNet(self.net.sizes[0], self.net.sizes[1:-1], weights=weights)
