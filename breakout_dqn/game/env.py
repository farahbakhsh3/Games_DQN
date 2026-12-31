from typing import Callable, Optional, Tuple

import numpy as np

from game import settings as S
from game.action import Action
from game.breakout import Breakout, speed_for
from game.env_config import EnvConfig

SCALARS = 11
OBS_SIZE = SCALARS + S.BRICKS + S.BRICK_COLS        # 119


def observe_game(g: Breakout) -> np.ndarray:
    """Observation of a game state (see ``BreakoutEnv``)."""
    o = np.zeros(OBS_SIZE, np.float32)
    land = g.landing_x
    vmax = S.SPEED_MAX
    o[0] = g.paddle_x / S.W
    o[1] = g.paddle_w / S.PADDLE_W
    o[2] = g.x / S.W
    o[3] = min(1.0, g.y / S.H)
    o[4] = g.vx / vmax
    o[5] = g.vy / vmax
    o[6] = land / S.W
    o[7] = max(-1.0, min(1.0, (land - g.paddle_x) / (3.0 * S.PADDLE_W)))
    o[8] = g.speed / vmax
    o[9] = g.lives / 3.0
    if g.serving:
        o[10] = 1.0
    elif g.vy != 0:
        # physics steps until the ball is back on the paddle line (walls / ceiling only)
        dist = (S.PADDLE_Y - S.BALL_R - g.y) if g.vy > 0 else (g.y - S.BALL_R) + (S.PADDLE_Y - 2 * S.BALL_R)
        o[10] = min(1.0, dist / abs(g.vy) / 100.0)
    bricks = np.array(g.bricks, np.float32)
    o[SCALARS:SCALARS + S.BRICKS] = bricks
    o[SCALARS + S.BRICKS:] = bricks.reshape(S.BRICK_ROWS, S.BRICK_COLS).sum(axis=0) / S.BRICK_ROWS
    return o


def game_from_obs(o, lives_total: int = S.LIVES) -> Breakout:
    """Rebuilds a (deterministic) game state from an observation; used by planning agents.
    The random generator is irrelevant while the ball is flying."""
    g = Breakout(0, lives=lives_total)
    vmax = S.SPEED_MAX
    g.paddle_x = float(o[0]) * S.W
    g.paddle_w = float(o[1]) * S.PADDLE_W
    g.x, g.y = float(o[2]) * S.W, float(o[3]) * S.H
    g.vx, g.vy = float(o[4]) * vmax, float(o[5]) * vmax
    g.lives = int(round(float(o[9]) * 3.0))
    g.serving = S.SERVE_STEPS if o[10] >= 1.0 and g.vy == 0 and g.vx == 0 else 0
    g.bricks = [1 if v > 0.5 else 0 for v in o[SCALARS:SCALARS + S.BRICKS]]
    g.remaining = sum(g.bricks)
    # infer the speed state: the current speed is a function of hits / boost
    sp = float(o[8]) * vmax
    g.boost = False
    g.hits = 0
    for boost in (False, True):
        for hits in range(0, 400, S.SPEED_EVERY):
            if abs(speed_for(hits, boost) - sp) < 0.05:
                g.hits, g.boost = hits, boost
                break
        else:
            continue
        break
    return g


class BreakoutEnv:
    """Gym-like reinforcement-learning environment around ``Breakout``.

    Actions: 0 stay, 1 left, 2 right. One decision = ``frame_skip`` physics steps.

    Observation (119 floats):
        0   paddle centre x / W            1   paddle width / normal width
        2,3 ball x / W, y / H              4,5 ball velocity / max speed
        6   x where the ball will reach the paddle line (walls only) / W
        7   (that x - paddle x) / 3 paddle widths, clipped to [-1, 1]
        8   ball speed / max speed         9   lives / 3
        10  1 while the ball waits on the paddle, otherwise time until it is back / 100 steps
        11-106  the 96 bricks (row-major, 1 = present)
        107-118 fraction of each brick column that is still there

    ``info["score"]`` = points, plus ``bricks``, ``walls``, ``lives``.
    ``terminated`` = all lives lost, ``truncated`` = ``max_steps`` decisions reached.
    """

    n_actions = Action.count()
    OBS_SIZE = OBS_SIZE

    def __init__(self, config: Optional[EnvConfig] = None, max_steps: int = 0,
                 seed: Optional[int] = None):
        self.config = config or EnvConfig()
        self.max_steps = int(max_steps)             # 0 = never truncate
        self.game = Breakout(seed, self.config.lives)
        self.steps = 0

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        self.game = Breakout(seed, self.config.lives) if seed is not None else self.game
        if seed is None:
            self.game.reset()
        self.steps = 0
        return self.observe()

    def step(self, action: int, on_frame: Optional[Callable[["BreakoutEnv"], None]] = None
             ) -> Tuple[np.ndarray, float, bool, bool, dict]:
        g, r = self.game, self.config.rewards
        direction = Action.direction(action)
        reward = -r.time_penalty
        coming = g.vy > 0 and not g.serving
        if coming:
            reward -= r.track_penalty * min(3.0, abs(g.landing_x - g.paddle_x) / S.PADDLE_W)
        for _ in range(self.config.frame_skip):
            ev = g.step(direction)
            reward += r.brick_reward * ev.points / 3.0
            if ev.wall_cleared:
                reward += r.wall_bonus
            if ev.paddle_hit:
                reward += r.paddle_hit_reward
            if ev.life_lost:
                reward -= r.life_penalty
            if on_frame is not None:
                on_frame(self)
            if g.game_over:
                break
        self.steps += 1
        terminated = g.game_over
        truncated = (not terminated) and self.max_steps > 0 and self.steps >= self.max_steps
        info = {"score": g.score, "bricks": g.bricks_broken, "walls": g.walls, "lives": g.lives}
        return self.observe(), float(reward), terminated, truncated, info

    def observe(self) -> np.ndarray:
        return observe_game(self.game)
