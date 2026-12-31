"""All the boards a piece can produce, and numbers that describe them (numpy, vectorised).

An *afterstate* is the board right after a piece is dropped and the full lines are removed.
``afterstates`` builds every legal one for the current piece at once; ``board_features`` turns
them into the classic Tetris evaluation numbers. The environment shows the first five of them
to the agent, and the hybrid (TD) agent learns a value function over all nine.
"""
from typing import List, Tuple

import numpy as np

from game import settings as S
from game.pieces import rotation_count, shape_of
from game.tetris import Tetris

FEATURES = 9
FEATURE_NAMES = ("lines", "holes", "bumpiness", "max height", "total height", "row transitions",
                 "column transitions", "wells", "landing height")


def afterstates(game: Tetris, kind: str = None) -> Tuple[List[int], np.ndarray, np.ndarray, np.ndarray]:
    """Returns (actions, grids (K,20,10) bool, lines (K,), landing height (K,)) for every legal
    placement of piece ``kind`` (default: the current piece) on ``game.grid``."""
    return afterstates_of_grid(game.grid > 0, kind or game.current)


def afterstates_of_grid(base: np.ndarray, kind: str):
    """Same as ``afterstates`` for a boolean board (20, 10) - used to search further ahead."""
    heights = np.where(base.any(axis=0), S.ROWS - base.argmax(axis=0), 0)
    actions, cells, landing = [], [], []
    for rot in range(rotation_count(kind)):
        shape = shape_of(kind, rot)
        for x in range(S.COLS - shape.width + 1):
            y = min(S.ROWS - int(heights[x + c]) - 1 - shape.bottoms[c] for c in range(shape.width))
            if y >= 0:
                actions.append(rot * S.COLS + x)
                cells.append([(y + r, x + c) for r, c in shape.cells])
                landing.append(S.ROWS - (y + shape.height))
    if not actions:
        return [], np.zeros((0, S.ROWS, S.COLS), bool), np.zeros(0, np.int64), np.zeros(0, np.int64)
    k = len(actions)
    return (actions,) + _drop(base, np.array(cells), k) + (np.array(landing),)


def _drop(base: np.ndarray, cells: np.ndarray, k: int):
    grids = np.repeat(base[None], k, axis=0)
    grids[np.arange(k)[:, None], cells[:, :, 0], cells[:, :, 1]] = True
    full = grids.all(axis=2)
    lines = full.sum(axis=1)
    grids = grids & ~full[:, :, None]                       # remove the full rows ...
    order = np.argsort(~full, axis=1, kind="stable")        # ... and let the rest fall
    return np.take_along_axis(grids, order[:, :, None], axis=1), lines


def board_features(grids: np.ndarray, lines: np.ndarray, landing: np.ndarray) -> np.ndarray:
    """(K,20,10) boards -> (K, 9) float32, every number scaled to roughly 0..1."""
    k = len(grids)
    h = np.where(grids.any(axis=1), S.ROWS - grids.argmax(axis=1), 0)          # (K, 10)
    holes = (h - grids.sum(axis=1)).sum(axis=1)
    bump = np.abs(np.diff(h, axis=1)).sum(axis=1)
    padded = np.pad(grids, ((0, 0), (0, 0), (1, 1)), constant_values=True)
    row_trans = (padded[:, :, 1:] != padded[:, :, :-1]).sum(axis=(1, 2))
    col_pad = np.concatenate([np.zeros((k, 1, S.COLS), bool), grids, np.ones((k, 1, S.COLS), bool)], axis=1)
    col_trans = (col_pad[:, 1:, :] != col_pad[:, :-1, :]).sum(axis=(1, 2))
    wall = np.full((k, 1), S.ROWS)
    left = np.concatenate([wall, h[:, :-1]], axis=1)
    right = np.concatenate([h[:, 1:], wall], axis=1)
    wells = np.maximum(0, np.minimum(left, right) - h).sum(axis=1)
    return np.stack([lines / 4.0, holes / 20.0, bump / 40.0, h.max(axis=1) / 20.0, h.sum(axis=1) / 100.0,
                     row_trans / 100.0, col_trans / 100.0, wells / 50.0, landing / 20.0],
                    axis=1).astype(np.float32)
