"""The hybrid agent as a ``QAgent``: it rebuilds the game from the observation and plans."""
from typing import List, Optional

import numpy as np

from game import settings as S
from game.action import Action
from game.env import game_from_obs
from learning.batch import Batch
from learning.learn_result import LearnResult
from learning.network_spec import NetworkSpec
from learning.planner import N_FEATURES, OFFSETS, PlanConfig, direction_for, plan_values
from learning.q_agent import QAgent
from learning.value_net import ValueNet

BIG = 1e3


class HybridAgent(QAgent):
    """Chooses the paddle offset with the best planned value and moves the paddle towards it.

    ``q_values`` returns a large number for the chosen action (and 0 for the others) so the
    evaluator / viewer can use it like any other agent. Nothing here is trained by gradient
    steps on a batch; use ``learning.td_trainer`` for learning.
    """

    def __init__(self, net: ValueNet, depth: int = 1, plan: Optional[PlanConfig] = None,
                 lives: int = S.LIVES):
        super().__init__(NetworkSpec(0, Action.count(), [], False))
        self.net = net
        self.depth = int(depth)
        self.plan = plan or PlanConfig()
        self.lives = lives
        self.last_offset = 0.0

    def choose(self, obs) -> int:
        """-1, 0 or +1 for one observation."""
        g = game_from_obs(obs, self.lives)
        if g.serving:
            return 0
        values = plan_values(self.net, self.plan, g, self.depth)
        self.last_offset = OFFSETS[int(np.argmax(values))]
        return direction_for(g, self.last_offset, self.plan.frame_skip)

    def q_values(self, obs_batch) -> np.ndarray:
        obs_batch = np.asarray(obs_batch, np.float32)
        q = np.zeros((len(obs_batch), Action.count()), np.float32)
        for i, o in enumerate(obs_batch):
            d = self.choose(o)
            q[i, {0: Action.STAY, -1: Action.LEFT, 1: Action.RIGHT}[d]] = BIG
        return q

    def learn(self, batch: Batch) -> LearnResult:
        raise NotImplementedError("the hybrid agent is trained with `main.py td`")

    def set_learning_rate(self, lr: float) -> None:
        pass

    def get_weights(self) -> List[np.ndarray]:
        return self.net.get_weights()

    def set_weights(self, weights: List[np.ndarray]) -> None:
        hidden = self.net.sizes[1:-1]
        self.net = ValueNet(N_FEATURES, hidden, weights=weights)
