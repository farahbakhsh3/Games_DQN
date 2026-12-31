"""Numbers that describe a position for the value network (from the mover's point of view)."""
from typing import Sequence

import numpy as np

from game import settings as S
from game.backgammon import Position

N_FEATURES = 24 * 8 + 6          # 4 "at least k" flags for my points, 4 for the opponent's, 6 scalars


def position_features(positions: Sequence[Position]) -> np.ndarray:
    k = len(positions)
    board = np.array([p.board for p in positions], np.int32).reshape(k, S.POINTS)
    mine, opp = np.maximum(board, 0), np.maximum(-board, 0)
    blocks = [(mine >= j) for j in range(1, 5)] + [(opp >= j) for j in range(1, 5)]
    x = np.concatenate([b.astype(np.float32) for b in blocks], axis=1)
    scalars = np.array([[p.bar / S.CHECKERS, p.opp_bar / S.CHECKERS, p.off / S.CHECKERS,
                         p.opp_off / S.CHECKERS, p.pips() / S.PIP_TOTAL, p.opp_pips() / S.PIP_TOTAL]
                        for p in positions], np.float32).reshape(k, 6)
    return np.concatenate([x, scalars], axis=1)


def values_of(net, positions: Sequence[Position]) -> np.ndarray:
    """Win probability for the player who just moved to each position (a win is exactly 1)."""
    if not positions:
        return np.zeros(0, np.float32)
    v = net.value(position_features(positions)).astype(np.float32)
    won = np.array([p.won() for p in positions])
    v[won] = 1.0
    return v
