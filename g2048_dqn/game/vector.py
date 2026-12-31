"""Fast, vectorised 2048 moves for many boards at once (numpy only).

Boards are arrays of tile exponents with shape (N, 16) (row-major, 0 = empty). Sliding a row
is a table lookup: a row of four exponents (each 0..15) is a 16-bit number, and a table of all
65536 rows gives the slid row, the score and the exponents created.
"""
import numpy as np

from game import settings as S
from game.board import slide_row

_POW = np.array([1, 16, 256, 4096], np.int64)


def _build_tables():
    codes = np.arange(65536)
    rows = np.stack([(codes >> (4 * k)) & 15 for k in range(4)], axis=1)
    new_rows = np.zeros_like(rows)
    score = np.zeros(65536, np.int64)
    exps = np.zeros(65536, np.int64)
    for code in range(65536):
        new, sc, ex = slide_row(tuple(int(v) for v in rows[code]))
        new_rows[code] = new
        score[code], exps[code] = sc, ex
    new_codes = (new_rows * _POW).sum(axis=1)
    return new_rows.astype(np.uint8), new_codes, score, exps


ROW_NEW, ROW_CODE, ROW_SCORE, ROW_EXPS = _build_tables()


def slide(boards: np.ndarray, action: int):
    """Slide all ``boards`` (N, 16) in direction ``action`` (0 up, 1 right, 2 down, 3 left).

    Returns (new_boards (N, 16) uint8, score_gain (N,), merge_exps (N,), moved (N,) bool)."""
    n = len(boards)
    b = boards.reshape(n, 4, 4)
    if action == 3:         # left
        view = b
    elif action == 1:       # right
        view = b[:, :, ::-1]
    elif action == 0:       # up
        view = b.transpose(0, 2, 1)
    else:                   # down
        view = b.transpose(0, 2, 1)[:, :, ::-1]
    codes = (view.astype(np.int64) * _POW).sum(axis=2)              # (N, 4)
    out = ROW_NEW[codes]                                            # (N, 4, 4)
    score = ROW_SCORE[codes].sum(axis=1)
    exps = ROW_EXPS[codes].sum(axis=1)
    if action == 1:
        out = out[:, :, ::-1]
    elif action == 0:
        out = out.transpose(0, 2, 1)
    elif action == 2:
        out = out[:, :, ::-1].transpose(0, 2, 1)
    out = np.ascontiguousarray(out).reshape(n, 16)
    moved = (out != boards).any(axis=1)
    return out, score, exps, moved


def spawn(boards: np.ndarray, rng: np.random.Generator) -> None:
    """Adds a random tile (2 w.p. 0.9, else 4) to every board that has an empty cell (in place)."""
    empty = boards == 0
    has = empty.any(axis=1)
    noise = rng.random(boards.shape)
    noise[~empty] = -1.0
    pos = noise.argmax(axis=1)
    value = np.where(rng.random(len(boards)) < S.SPAWN_FOUR_PROB, 2, 1).astype(np.uint8)
    rows = np.nonzero(has)[0]
    boards[rows, pos[rows]] = value[rows]


def new_boards(n: int, rng: np.random.Generator) -> np.ndarray:
    boards = np.zeros((n, 16), np.uint8)
    spawn(boards, rng)
    spawn(boards, rng)
    return boards


def legal(boards: np.ndarray) -> np.ndarray:
    """(N, 4) bool: which moves change each board."""
    return np.stack([slide(boards, a)[3] for a in range(4)], axis=1)
