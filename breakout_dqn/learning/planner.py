"""Model-based planning for Breakout.

The game is deterministic once the ball is flying, so an agent can *try* things in a copy of the
game. The decision that really matters is *where on the paddle to hit the ball*: the
bounce angle (and with it the next bricks hit, tunnels through the wall ...) depends on it.

* ``Controller`` : a fixed low-level skill - move the paddle so that the ball will land at a
  chosen offset (-1 = left edge ... +1 = right edge) of the paddle.
* ``rollout``    : play a copy of the game with that skill until the next paddle hit (or a
  miss / a cleared wall) and report what it earned.
* ``features``   : a short description of a state right after a hit; a value network turns it
  into "how many points will this still bring (discounted by time)".
* ``plan_values``: value of every offset = reward of the rollout + discount * value of the
  state it ends in (depth 2 looks one more rally ahead).
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from game import settings as S
from game.breakout import Breakout, predict_landing

OFFSETS = (-0.85, -0.55, -0.25, 0.0, 0.25, 0.55, 0.85)
N_OFFSETS = len(OFFSETS)
MAX_ROLLOUT_STEPS = 600                     # physics steps; a rally normally takes 60-250
N_FEATURES = 7 + S.BRICK_COLS + S.BRICK_ROWS            # 27
HIT, MISS, WALL, CAP, OVER = "hit", "miss", "wall", "cap", "over"


@dataclass(frozen=True)
class PlanConfig:
    """Numbers that define the planning problem (stored in the checkpoint)."""
    gamma_step: float = 0.999        # discount per physics step (time matters: score fast)
    point_scale: float = 0.1         # reward = points * point_scale
    miss_penalty: float = 5.0        # value lost when the ball is missed
    frame_skip: int = S.FRAME_SKIP   # the paddle direction is re-decided every N physics steps

    def to_dict(self) -> dict:
        return {"gamma_step": self.gamma_step, "point_scale": self.point_scale,
                "miss_penalty": self.miss_penalty, "frame_skip": self.frame_skip}

    @classmethod
    def from_dict(cls, d: dict) -> "PlanConfig":
        base = cls()
        return cls(float(d.get("gamma_step", base.gamma_step)), float(d.get("point_scale", base.point_scale)),
                   float(d.get("miss_penalty", base.miss_penalty)), int(d.get("frame_skip", base.frame_skip)))


def direction_for(game: Breakout, offset: float, frame_skip: int) -> int:
    """Paddle direction (-1, 0, 1) for the next ``frame_skip`` physics steps so that the ball
    meets the paddle at ``offset`` (the position is chosen to end as close to the goal as the
    18 px moves allow)."""
    half = game.paddle_w / 2.0
    goal = game.landing_x - offset * half
    step = S.PADDLE_SPEED * frame_skip
    lo, hi = half, S.W - half
    best, best_err = 0, abs(min(hi, max(lo, game.paddle_x)) - goal)
    for d in (-1, 1):
        err = abs(min(hi, max(lo, game.paddle_x + d * step)) - goal)
        if err < best_err - 1e-9:
            best, best_err = d, err
    return best


@dataclass
class Rollout:
    points: int          # points scored on the way
    steps: int           # physics steps used
    end: str             # HIT | MISS | WALL | CAP | OVER
    game: Breakout       # the game state at the end


def rollout(game: Breakout, offset: float, frame_skip: int = S.FRAME_SKIP,
            max_steps: int = MAX_ROLLOUT_STEPS, copy: bool = True) -> Rollout:
    """Plays (a copy of) ``game`` with the controller until the next paddle hit."""
    g = game.copy() if copy else game
    points, steps = 0, 0
    while steps < max_steps:
        d = direction_for(g, offset, frame_skip)
        for _ in range(frame_skip):
            ev = g.step(d)
            steps += 1
            points += ev.points
            if ev.life_lost:
                return Rollout(points, steps, OVER if g.game_over else MISS, g)
            if ev.wall_cleared:
                return Rollout(points, steps, WALL, g)
            if ev.paddle_hit:
                return Rollout(points, steps, HIT, g)
    return Rollout(points, steps, CAP, g)


def features(game: Breakout) -> np.ndarray:
    """27 numbers describing a state (normally the one right after a paddle hit)."""
    f = np.zeros(N_FEATURES, np.float32)
    f[0] = game.x / S.W
    f[1] = game.vx / S.SPEED_MAX
    f[2] = game.vy / S.SPEED_MAX
    f[3] = game.speed / S.SPEED_MAX
    f[4] = 1.0 if game.paddle_w < S.PADDLE_W else 0.0
    f[5] = game.remaining / S.BRICKS
    f[6] = 1.0 if game.boost else 0.0
    b = np.array(game.bricks, np.float32).reshape(S.BRICK_ROWS, S.BRICK_COLS)
    f[7:7 + S.BRICK_COLS] = b.sum(axis=0) / S.BRICK_ROWS
    f[7 + S.BRICK_COLS:] = b.sum(axis=1) / S.BRICK_COLS
    return f


def candidate_backups(game: Breakout, cfg: PlanConfig):
    """For every offset: (reward, discount, terminal, next-state features, next game, end).

    ``reward`` already contains the miss penalty; terminal candidates are not bootstrapped."""
    rewards = np.zeros(N_OFFSETS, np.float32)
    discounts = np.zeros(N_OFFSETS, np.float32)
    terminal = np.zeros(N_OFFSETS, np.float32)
    feats = np.zeros((N_OFFSETS, N_FEATURES), np.float32)
    nexts: List[Breakout] = []
    ends: List[str] = []
    for k, off in enumerate(OFFSETS):
        r = rollout(game, off, cfg.frame_skip)
        rewards[k] = r.points * cfg.point_scale
        discounts[k] = cfg.gamma_step ** r.steps
        if r.end == MISS:
            rewards[k] -= cfg.miss_penalty
            terminal[k] = 1.0
        elif r.end == OVER:
            rewards[k] -= cfg.miss_penalty
            terminal[k] = 1.0
        else:
            feats[k] = features(r.game)
        nexts.append(r.game)
        ends.append(r.end)
    return rewards, discounts, terminal, feats, nexts, ends


def plan_values(net, cfg: PlanConfig, game: Breakout, depth: int = 1) -> np.ndarray:
    """Value of each offset (length N_OFFSETS). depth 2 adds the best follow-up rally."""
    rewards, discounts, terminal, feats, nexts, ends = candidate_backups(game, cfg)
    v = net.value(feats)
    if depth >= 2:
        for k in range(N_OFFSETS):
            if terminal[k] == 0.0 and ends[k] in (HIT, WALL):
                v[k] = plan_values(net, cfg, nexts[k], depth - 1).max()
    return rewards + discounts * (1.0 - terminal) * v
