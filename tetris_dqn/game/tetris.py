"""The rules of Tetris (no pygame, no learning).

The agent plays with *placements*: for every piece it chooses a rotation and a column and the
piece is dropped straight down (the usual simplification for Tetris AI - it ignores moves that
need to slide a piece under an overhang). A 7-bag randomiser deals the pieces and the next
piece is always visible. The human version uses the same board with a falling piece.
"""
import random
from typing import List, NamedTuple, Optional, Tuple

import numpy as np

from game import settings as S
from game.pieces import KINDS, SHAPES, Shape, rotation_count, shape_of


class PlaceResult(NamedTuple):
    placed: bool            # False = the placement was illegal (nothing happened)
    lines: int
    game_over: bool


def column_heights(grid: np.ndarray) -> np.ndarray:
    filled = grid > 0
    return np.where(filled.any(axis=0), S.ROWS - filled.argmax(axis=0), 0)


def count_holes(grid: np.ndarray) -> int:
    """Empty cells that have a filled cell somewhere above them."""
    heights = column_heights(grid)
    return int((heights - (grid > 0).sum(axis=0)).sum())


def bumpiness(grid: np.ndarray) -> int:
    heights = column_heights(grid)
    return int(np.abs(np.diff(heights)).sum())


class Tetris:
    """A game of Tetris played by placing pieces."""

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)
        self.reset()

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.rng = random.Random(seed)
        self.grid = np.zeros((S.ROWS, S.COLS), np.uint8)       # 0 empty, 1-7 = kind of the locked cell
        self.bag: List[str] = []
        self.score = 0
        self.lines = 0
        self.pieces = 0
        self.level = 0
        self.game_over = False
        self.current = self._draw()
        self.next = self._draw()

    # ------------------------------------------------------------------ pieces
    def _draw(self) -> str:
        if not self.bag:
            self.bag = list(KINDS)
            self.rng.shuffle(self.bag)
        return self.bag.pop()

    # --------------------------------------------------------------- placements
    def landing_row(self, shape: Shape, x: int, heights: Optional[np.ndarray] = None) -> int:
        """Row of the piece's top edge after a straight drop at column ``x`` (< 0 = does not fit)."""
        if heights is None:
            heights = column_heights(self.grid)
        return min(S.ROWS - int(heights[x + c]) - 1 - shape.bottoms[c] for c in range(shape.width))

    def legal_actions(self) -> List[int]:
        if self.game_over:
            return []
        heights = column_heights(self.grid)
        out = []
        for rot in range(rotation_count(self.current)):
            shape = shape_of(self.current, rot)
            for x in range(S.COLS - shape.width + 1):
                if self.landing_row(shape, x, heights) >= 0:
                    out.append(rot * S.COLS + x)
        return out

    def place(self, action: int) -> PlaceResult:
        """Drops the current piece. An illegal action changes nothing."""
        if self.game_over:
            return PlaceResult(False, 0, True)
        rot, x = int(action) // S.COLS, int(action) % S.COLS
        if rot >= rotation_count(self.current):
            return PlaceResult(False, 0, False)
        shape = shape_of(self.current, rot)
        if x + shape.width > S.COLS:
            return PlaceResult(False, 0, False)
        y = self.landing_row(shape, x)
        if y < 0:
            return PlaceResult(False, 0, False)
        return self._lock(shape, x, y)

    def _lock(self, shape: Shape, x: int, y: int) -> PlaceResult:
        code = KINDS.index(shape.kind) + 1
        for r, c in shape.cells:
            self.grid[y + r, x + c] = code
        full = self.grid.all(axis=1)
        lines = int(full.sum())
        if lines:
            keep = self.grid[~full]
            self.grid = np.vstack([np.zeros((lines, S.COLS), np.uint8), keep])
        self.lines += lines
        self.score += S.LINE_SCORE[lines] * (self.level + 1)
        self.level = self.lines // S.LINES_PER_LEVEL
        self.pieces += 1
        self.current, self.next = self.next, self._draw()
        self.game_over = not self.legal_actions()
        return PlaceResult(True, lines, self.game_over)

    # ----------------------------------------------------- features of the board
    @property
    def holes(self) -> int:
        return count_holes(self.grid)

    @property
    def bumpiness(self) -> int:
        return bumpiness(self.grid)

    @property
    def max_height(self) -> int:
        return int(column_heights(self.grid).max())

    def copy(self) -> "Tetris":
        other = Tetris.__new__(Tetris)
        other.rng = random.Random()
        other.rng.setstate(self.rng.getstate())
        other.grid = self.grid.copy()
        other.bag = list(self.bag)
        other.score, other.lines, other.pieces, other.level = self.score, self.lines, self.pieces, self.level
        other.game_over, other.current, other.next = self.game_over, self.current, self.next
        return other

    # -------------------------------------------- falling piece (human version)
    def spawn_position(self, kind: Optional[str] = None, rotation: int = 0) -> Tuple[int, int]:
        shape = shape_of(kind or self.current, rotation)
        return 0, (S.COLS - shape.width) // 2

    def fits(self, shape: Shape, y: int, x: int) -> bool:
        for r, c in shape.cells:
            rr, cc = y + r, x + c
            if cc < 0 or cc >= S.COLS or rr >= S.ROWS:
                return False
            if rr >= 0 and self.grid[rr, cc]:
                return False
        return True

    def lock_at(self, shape: Shape, y: int, x: int) -> PlaceResult:
        """Locks a piece of the human version where it stands."""
        result = self._lock(shape, x, y)
        return result
