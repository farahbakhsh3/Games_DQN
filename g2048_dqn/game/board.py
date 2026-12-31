"""The rules of 2048 (no pygame, no learning).

Tiles are stored as exponents: 0 = empty, k = the tile 2**k. Sliding a row is a pure function
of the row, so the results are cached - that makes simulation fast enough for RL.
"""
import random
from typing import Dict, List, NamedTuple, Optional, Tuple

from game import settings as S
from game.action import Action

Row = Tuple[int, ...]
_CACHE: Dict[Row, Tuple[Row, int, int]] = {}


def slide_row(row: Row) -> Tuple[Row, int, int]:
    """Slide a row to the left. Returns (new_row, score_gain, merge_exponents).

    score_gain = sum of the values of the tiles created by merges (the usual 2048 score);
    merge_exponents = sum of the exponents of those tiles (a smoother measure of progress).
    """
    hit = _CACHE.get(row)
    if hit is not None:
        return hit
    tiles = [v for v in row if v]
    out: List[int] = []
    score = exps = 0
    i = 0
    while i < len(tiles):
        if i + 1 < len(tiles) and tiles[i] == tiles[i + 1]:
            out.append(tiles[i] + 1)
            score += 1 << (tiles[i] + 1)
            exps += tiles[i] + 1
            i += 2
        else:
            out.append(tiles[i])
            i += 1
    out.extend([0] * (len(row) - len(out)))
    result = (tuple(out), score, exps)
    _CACHE[row] = result
    return result


class MoveResult(NamedTuple):
    moved: bool             # False = nothing slid (an illegal move: no tile is added)
    score_gain: int
    merge_exps: int
    spawned: Optional[Tuple[int, int]]      # (row, col) of the new tile
    merges: Tuple[Tuple[int, int], ...]     # cells where tiles merged (for animation)
    game_over: bool


class Board:
    """A 2048 game."""

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)
        self.reset()

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.rng = random.Random(seed)
        n = S.SIZE
        self.rows: Tuple[Row, ...] = tuple((0,) * n for _ in range(n))
        self.score = 0
        self.moves = 0
        self.max_exp = 0
        self._spawn()
        self._spawn()

    # ------------------------------------------------------------------ moves
    @staticmethod
    def _apply(rows: Tuple[Row, ...], action: int):
        """Slides ``rows``; returns (new_rows, score, exps)."""
        n = len(rows)
        if action == Action.LEFT:
            res = [slide_row(r) for r in rows]
            new = tuple(r[0] for r in res)
        elif action == Action.RIGHT:
            res = [slide_row(r[::-1]) for r in rows]
            new = tuple(r[0][::-1] for r in res)
        else:
            cols = [tuple(rows[i][j] for i in range(n)) for j in range(n)]
            if action == Action.UP:
                res = [slide_row(c) for c in cols]
                out = [r[0] for r in res]
            else:
                res = [slide_row(c[::-1]) for c in cols]
                out = [r[0][::-1] for r in res]
            new = tuple(tuple(out[j][i] for j in range(n)) for i in range(n))
        return new, sum(r[1] for r in res), sum(r[2] for r in res)

    def legal_moves(self) -> Tuple[bool, bool, bool, bool]:
        return tuple(self._apply(self.rows, a)[0] != self.rows for a in Action)

    @property
    def game_over(self) -> bool:
        return not any(self.legal_moves())

    def empty_cells(self) -> List[Tuple[int, int]]:
        return [(i, j) for i, row in enumerate(self.rows) for j, v in enumerate(row) if v == 0]

    def _spawn(self) -> Optional[Tuple[int, int]]:
        cells = self.empty_cells()
        if not cells:
            return None
        i, j = self.rng.choice(cells)
        value = 2 if self.rng.random() < S.SPAWN_FOUR_PROB else 1
        grid = [list(r) for r in self.rows]
        grid[i][j] = value
        self.rows = tuple(tuple(r) for r in grid)
        self.max_exp = max(self.max_exp, value)
        return (i, j)

    def move(self, action: int) -> MoveResult:
        old = self.rows
        new, score, exps = self._apply(old, Action(int(action)))
        if new == old:
            return MoveResult(False, 0, 0, None, (), self.game_over)
        merges = tuple((i, j) for i in range(S.SIZE) for j in range(S.SIZE)
                       if new[i][j] > 1 and self._merged_here(old, new, i, j))
        self.rows = new
        self.score += score
        self.moves += 1
        self.max_exp = max(self.max_exp, max(max(r) for r in new))
        spawned = self._spawn()
        return MoveResult(True, score, exps, spawned, merges, self.game_over)

    @staticmethod
    def _merged_here(old, new, i, j) -> bool:
        """Cheap approximation used only for animation: a tile bigger than anything in the old
        board's same row and column was just made by a merge."""
        value = new[i][j]
        return value > max(max(old[i]), max(old[k][j] for k in range(len(old))))

    @property
    def max_tile(self) -> int:
        return 1 << self.max_exp if self.max_exp else 0

    def copy(self) -> "Board":
        other = Board.__new__(Board)
        other.rng = random.Random()
        other.rng.setstate(self.rng.getstate())
        other.rows, other.score, other.moves, other.max_exp = self.rows, self.score, self.moves, self.max_exp
        return other
