from typing import Callable, Optional, Tuple

import numpy as np

from game import settings as S
from game.action import Action
from game.env_config import EnvConfig
from game.pieces import KINDS
from game.afterstate import afterstates, board_features
from game.tetris import Tetris

LINE_TABLE = (0.0, 1.0, 3.0, 5.0, 8.0)


class TetrisEnv:
    """Gym-like reinforcement-learning environment around ``Tetris``.

    Actions: ``rotation * 10 + column`` (40). The piece is dropped straight down; illegal
    placements are masked.

    Observation (454 floats):
        0-199    the board (row by row, 1 = filled)
        200-206  one-hot of the current piece (I O T S Z J L)
        207-213  one-hot of the next piece
        214-253  1 if placement k fits (the legal actions)
        254-453  look-ahead, 5 numbers for each placement k (all 0 for illegal ones): what the
                 board looks like right after the piece is dropped and full lines are removed:
                 lines cleared / 4, holes / 20, bumpiness / 40, tallest column / 20,
                 total height of all columns / 100

    ``step`` returns ``(obs, reward, terminated, truncated, info)``; ``info["score"]`` is the
    number of lines cleared. ``terminated`` = game over, ``truncated`` = ``max_steps`` reached.
    """

    n_actions = Action.count()
    BOARD = S.ROWS * S.COLS
    OBS_SIZE = BOARD + 14 + S.ACTIONS + 5 * S.ACTIONS
    FEATURES = 5

    def __init__(self, config: Optional[EnvConfig] = None, max_steps: int = 0,
                 seed: Optional[int] = None):
        self.config = config or EnvConfig()
        self.max_steps = int(max_steps)             # 0 = never truncate
        self.game = Tetris(seed)
        self.steps = 0
        self.invalid = 0

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        self.game.reset(seed)
        self.steps = 0
        self.invalid = 0
        return self.observe()

    def step(self, action: int, on_frame: Optional[Callable[["TetrisEnv"], None]] = None
             ) -> Tuple[np.ndarray, float, bool, bool, dict]:
        g, r = self.game, self.config.rewards
        holes, bump, height = g.holes, g.bumpiness, g.max_height
        result = g.place(action)
        if not result.placed:
            reward = -r.invalid_penalty
            self.invalid += 1
        else:
            reward = (r.line_reward * LINE_TABLE[result.lines] + r.survive_reward
                      - r.hole_penalty * (g.holes - holes)
                      - r.bump_penalty * (g.bumpiness - bump)
                      - r.height_penalty * (g.max_height - height))
        terminated = g.game_over
        if terminated:
            reward -= r.game_over_penalty
        self.steps += 1
        truncated = (not terminated) and self.max_steps > 0 and self.steps >= self.max_steps
        if on_frame is not None:
            on_frame(self)
        info = {"score": g.lines, "lines": g.lines, "points": g.score, "pieces": g.pieces,
                "invalid": self.invalid}
        return self.observe(), reward, terminated, truncated, info

    # ------------------------------------------------------------ observation
    def observe(self) -> np.ndarray:
        g = self.game
        obs = np.zeros(self.OBS_SIZE, np.float32)
        obs[:self.BOARD] = (g.grid > 0).reshape(-1)
        obs[self.BOARD + KINDS.index(g.current)] = 1.0
        obs[self.BOARD + 7 + KINDS.index(g.next)] = 1.0
        if g.game_over:
            return obs
        feats = self.afterstate_features()
        legal_base = self.BOARD + 14
        for action, f in feats.items():
            obs[legal_base + action] = 1.0
            base = legal_base + S.ACTIONS + self.FEATURES * action
            obs[base:base + self.FEATURES] = f
        return obs

    def afterstate_features(self) -> dict:
        """{action: 5 look-ahead numbers} for every legal placement (computed in one numpy batch)."""
        actions, grids, lines, landing = afterstates(self.game)
        if not actions:
            return {}
        feats = board_features(grids, lines, landing)[:, :self.FEATURES]
        return {a: feats[i] for i, a in enumerate(actions)}
