from typing import Callable, Optional, Tuple

import numpy as np

from game import settings as S
from game.action import Action
from game.board import Board
from game.env_config import EnvConfig


def _monotonicity(rows) -> float:
    """1 when every row and column is sorted (up or down), lower when the board is messy."""
    n = len(rows)
    lines = [list(r) for r in rows] + [[rows[i][j] for i in range(n)] for j in range(n)]
    broken = 0
    for line in lines:
        up = sum(max(0, line[k + 1] - line[k]) for k in range(n - 1))
        down = sum(max(0, line[k] - line[k + 1]) for k in range(n - 1))
        broken += min(up, down)
    return max(0.0, 1.0 - broken / 40.0)


class Game2048Env:
    """Gym-like reinforcement-learning environment around ``Board``.

    Actions: 0 = up, 1 = right, 2 = down, 3 = left.

    Observation (276 floats):
        0-255    for each of the 16 cells (row by row) a one-hot of its tile exponent over 16
                 levels (0 = empty, k = tile 2**k)
        256-259  1 if the move up / right / down / left changes the board (the legal moves)
        260-275  look-ahead, for every move (up, right, down, left) four numbers about the board
                 right after the slide (before the new tile appears):
                   empty cells / 16, sum of the exponents of the tiles the move creates / 20,
                   1 if the biggest tile sits in a corner, monotonicity (0 = a messy board,
                   1 = every row and column is sorted)

    ``step`` returns ``(obs, reward, terminated, truncated, info)``; ``info["score"]`` is the
    usual 2048 score, ``info["max_tile"]`` the biggest tile. ``terminated`` = no move is left,
    ``truncated`` = ``max_steps`` reached.
    """

    n_actions = Action.count()
    OBS_SIZE = S.SIZE * S.SIZE * S.LEVELS + 4 + 4 * 4

    def __init__(self, config: Optional[EnvConfig] = None, max_steps: int = 0,
                 seed: Optional[int] = None):
        self.config = config or EnvConfig()
        self.max_steps = int(max_steps)             # 0 = never truncate
        self.board = Board(seed)
        self.steps = 0
        self.invalid = 0

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        self.board.reset(seed)
        self.steps = 0
        self.invalid = 0
        return self.observe()

    def step(self, action: int, on_frame: Optional[Callable[["Game2048Env"], None]] = None
             ) -> Tuple[np.ndarray, float, bool, bool, dict]:
        b, r = self.board, self.config.rewards
        record_before = b.max_exp
        result = b.move(action)
        if not result.moved:
            reward = -r.invalid_penalty
            self.invalid += 1
        else:
            reward = r.merge_reward * result.merge_exps
            if b.max_exp > record_before and b.max_exp >= 6:
                reward += r.new_tile_bonus * (b.max_exp - 5)
            if r.empty_reward:
                reward += r.empty_reward * len(b.empty_cells()) / (S.SIZE * S.SIZE)
        terminated = result.game_over
        if terminated:
            reward -= r.game_over_penalty
        self.steps += 1
        truncated = (not terminated) and self.max_steps > 0 and self.steps >= self.max_steps
        if on_frame is not None:
            on_frame(self)
        info = {"score": b.score, "max_tile": b.max_tile, "moves": b.moves,
                "invalid": self.invalid}
        return self.observe(), reward, terminated, truncated, info

    def observe(self) -> np.ndarray:
        obs = np.zeros(self.OBS_SIZE, np.float32)
        b = self.board
        for i, row in enumerate(b.rows):
            for j, v in enumerate(row):
                obs[(i * S.SIZE + j) * S.LEVELS + min(v, S.LEVELS - 1)] = 1.0
        base = S.SIZE * S.SIZE * S.LEVELS
        for a in Action:
            new, _, exps = Board._apply(b.rows, a)
            moved = new != b.rows
            obs[base + a] = 1.0 if moved else 0.0
            if not moved:
                continue                     # an illegal move has no look-ahead: stays zero
            f = base + 4 + 4 * a
            peak = max(max(r) for r in new)
            obs[f] = sum(v == 0 for r in new for v in r) / (S.SIZE * S.SIZE)
            obs[f + 1] = min(exps / 20.0, 1.0)
            obs[f + 2] = 1.0 if peak in (new[0][0], new[0][-1], new[-1][0], new[-1][-1]) else 0.0
            obs[f + 3] = _monotonicity(new)
        return obs
