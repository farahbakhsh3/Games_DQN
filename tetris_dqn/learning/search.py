"""Look-ahead over learned board values.

depth 1: score every placement of the current piece by  reward + gamma * V(board after it).
depth 2: the next piece is *known* in this game, so also try every placement of it after each
         first placement and keep the best (no averaging needed - nothing is random).
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from game import settings as S
from game.afterstate import afterstates_of_grid, board_features
from learning.value_net import ValueNet

LINE_TABLE = np.array([0.0, 1.0, 3.0, 5.0, 8.0])


@dataclass(frozen=True)
class SearchConfig:
    gamma: float = 0.99
    line_reward: float = 1.0
    survive_reward: float = 0.1
    game_over_penalty: float = 2.0

    def reward(self, lines: np.ndarray) -> np.ndarray:
        return self.line_reward * LINE_TABLE[lines] + self.survive_reward


def action_values(net: ValueNet, cfg: SearchConfig, grid: np.ndarray, kind: str,
                  next_kind: Optional[str], depth: int = 1) -> Tuple[List[int], np.ndarray]:
    """(legal actions, their values) for a boolean board and the current / next piece."""
    actions, grids, lines, landing = afterstates_of_grid(grid, kind)
    if not actions:
        return [], np.zeros(0)
    r = cfg.reward(lines)
    values = r + cfg.gamma * net.value(board_features(grids, lines, landing))
    if depth >= 2 and next_kind:
        for i in range(len(actions)):
            a2, g2, l2, h2 = afterstates_of_grid(grids[i], next_kind)
            if not a2:
                values[i] = r[i] - cfg.gamma * cfg.game_over_penalty
            else:
                second = cfg.reward(l2) + cfg.gamma * net.value(board_features(g2, l2, h2))
                values[i] = r[i] + cfg.gamma * second.max()
    return actions, values
