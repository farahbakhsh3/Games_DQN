"""An n-tuple network: the classic value function for 2048.

The value of a board is the sum of table lookups. Each lookup reads a small group of cells (a
"tuple") and uses the tile exponents in it as an address. The same four tuples are looked up in
all 8 rotations / mirror images of the board, which shares what is learnt between symmetric
positions. Tables are tiny to evaluate and, unlike a neural network, are updated exactly where a
position occurred - so this learns 2048 far faster than DQN.
"""
from typing import List, Optional

import numpy as np

LEVELS = 13                         # exponents 0..12 (tiles above 4096 share the top level)
TUPLES = ((0, 1, 2, 3, 4, 5), (4, 5, 6, 7, 8, 9), (0, 1, 2, 4, 5, 6), (4, 5, 6, 8, 9, 10))


def _symmetries() -> List[np.ndarray]:
    """The 8 cell permutations of the square (4 rotations x optional mirror)."""
    grid = np.arange(16).reshape(4, 4)
    out = []
    for k in range(4):
        rotated = np.rot90(grid, k)
        out.append(rotated.reshape(-1))
        out.append(rotated[:, ::-1].reshape(-1))
    return out


class NTupleNetwork:
    """Value function V(board) = sum of table entries. ``tables`` has shape (n_tuples, 13**6)."""

    def __init__(self, tables: Optional[np.ndarray] = None):
        self.size = LEVELS ** 6
        self.tables = (np.zeros((len(TUPLES), self.size), np.float32) if tables is None
                       else np.asarray(tables, np.float32))
        # lookup k = (tuple t, symmetry s): address = sum over positions of exponent * 13**pos
        cells, tables_of = [], []
        for t, cells_t in enumerate(TUPLES):
            for perm in _symmetries():
                cells.append(perm[list(cells_t)])
                tables_of.append(t)
        self.n_lookups = len(cells)
        weights = np.zeros((16, self.n_lookups), np.int64)
        for k, cs in enumerate(cells):
            for pos, cell in enumerate(cs):
                weights[cell, k] = LEVELS ** pos
        self.weights = weights
        self.offset = (np.array(tables_of, np.int64) * self.size)[None, :]

    def indices(self, boards: np.ndarray) -> np.ndarray:
        """(N, 16) exponents -> (N, 32) positions in the flattened tables."""
        return np.minimum(boards, LEVELS - 1).astype(np.int64) @ self.weights + self.offset

    def value(self, boards: np.ndarray) -> np.ndarray:
        return self.tables.reshape(-1)[self.indices(boards)].sum(axis=1)

    def update(self, boards: np.ndarray, delta: np.ndarray) -> None:
        """Adds ``delta[i]`` to every table entry used by board i."""
        idx = self.indices(boards)
        np.add.at(self.tables.reshape(-1), idx.reshape(-1),
                  np.repeat(delta.astype(np.float32), self.n_lookups))
