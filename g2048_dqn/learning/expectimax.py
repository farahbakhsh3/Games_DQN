"""Expectimax search on top of a learned afterstate value function (vectorised numpy).

depth 1 = greedy: pick the move with the best  reward + V(board after the slide).
depth 2 = also average over where the next tile may appear (2 or 4, any empty cell) and let the
          player choose its best next move; depth 3 and 4 repeat that. Deeper = stronger but
          slower (every level multiplies the work by roughly 60).
"""
import numpy as np

from game import settings as S
from game.vector import slide
from learning.ntuple import NTupleNetwork

NEG = -1e30


def _best(net: NTupleNetwork, states: np.ndarray, depth: int) -> np.ndarray:
    """Value of boards that are ready for the player to move (0 when no move is left)."""
    values = action_values(net, states, depth)
    best = values.max(axis=1)
    return np.where(best > NEG / 2, best, 0.0)


def action_values(net: NTupleNetwork, states: np.ndarray, depth: int = 1) -> np.ndarray:
    """(N, 16) boards -> (N, 4) value of each move (very negative when the move is illegal)."""
    out = np.full((len(states), 4), NEG)
    for a in range(4):
        after, score, _, moved = slide(states, a)
        out[:, a] = np.where(moved, score + _after_value(net, after, depth), NEG)
    return out


def _after_value(net: NTupleNetwork, after: np.ndarray, depth: int) -> np.ndarray:
    if depth <= 1:
        return net.value(after)
    n = len(after)
    empty = after == 0
    rows, cols = np.nonzero(empty)
    if len(rows) == 0:
        return net.value(after)
    count = empty.sum(axis=1)
    children, weights = [], []
    for value, prob in ((1, 1.0 - S.SPAWN_FOUR_PROB), (2, S.SPAWN_FOUR_PROB)):
        child = after[rows].copy()
        child[np.arange(len(rows)), cols] = value
        children.append(child)
        weights.append(prob / count[rows])
    child_values = _best(net, np.concatenate(children), depth - 1)
    expected = np.bincount(np.concatenate([rows, rows]),
                           weights=np.concatenate(weights) * child_values, minlength=n)
    return np.where(count > 0, expected, net.value(after))
