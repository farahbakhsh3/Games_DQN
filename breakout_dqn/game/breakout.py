"""The Breakout game: pure Python, deterministic given the seed, no pygame needed.

One call to ``step(direction)`` advances the world by one physics step (1/60 s).
The ball is served automatically after a short pause, so the only input is the paddle direction.
"""
import math
import random
from typing import List, Optional

from game import settings as S

LAUNCH = "launch"
_FOLD = 2.0 * (S.W - 2.0 * S.BALL_R)


def speed_for(hits: int, boost: bool = False) -> float:
    base = S.SPEED_BASE + S.SPEED_STEP * (hits // S.SPEED_EVERY) + (S.SPEED_BOOST if boost else 0.0)
    return min(S.SPEED_MAX, base)


def predict_landing(x: float, y: float, vx: float, vy: float) -> float:
    """x where the ball reaches the paddle line if only the side walls and the ceiling are in
    the way (bricks are ignored)."""
    r = S.BALL_R
    target = S.PADDLE_Y - r
    if vy == 0:
        return x
    if vy > 0:
        dist = max(0.0, target - y)
    else:
        dist = (y - r) + (target - r)
    t = dist / abs(vy)
    u = (x - r) + vx * t
    u = u % _FOLD
    if u > _FOLD / 2:
        u = _FOLD - u
    return u + r


class StepEvents:
    """What happened during one physics step."""
    __slots__ = ("points", "bricks", "paddle_hit", "life_lost", "wall_cleared", "launched")

    def __init__(self):
        self.points = 0
        self.bricks = 0
        self.paddle_hit = False
        self.life_lost = False
        self.wall_cleared = False
        self.launched = False


class Breakout:
    def __init__(self, seed: Optional[int] = None, lives: int = S.LIVES):
        self.rng = random.Random(seed)
        self.start_lives = lives
        self.reset(seed)

    # ------------------------------------------------------------------ state
    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.rng = random.Random(seed)
        self.lives = self.start_lives
        self.score = 0
        self.bricks_broken = 0
        self.walls = 0              # completed walls
        self.hits = 0               # paddle hits since the last life was lost / wall was built
        self.boost = False          # an upper-row brick was broken in this rally series
        self.paddle_w = float(S.PADDLE_W)
        self.steps = 0
        self.game_over = False
        self.paddle_x = S.W / 2.0   # centre of the paddle
        self._fill_wall()
        self._serve()

    def _fill_wall(self) -> None:
        self.bricks: List[int] = [1] * S.BRICKS     # row-major, 1 = present
        self.remaining = S.BRICKS

    def _serve(self) -> None:
        self.hits = 0
        self.boost = False
        self.paddle_w = float(S.PADDLE_W)
        self.serving = S.SERVE_STEPS
        self.x = self.paddle_x
        self.y = S.PADDLE_Y - S.BALL_R
        self.vx = self.vy = 0.0

    def copy(self) -> "Breakout":
        g = Breakout.__new__(Breakout)
        g.rng = random.Random()
        g.rng.setstate(self.rng.getstate())
        g.__dict__.update({k: v for k, v in self.__dict__.items() if k not in ("rng", "bricks")})
        g.bricks = self.bricks[:]
        return g

    @property
    def speed(self) -> float:
        return speed_for(self.hits, self.boost)

    @property
    def landing_x(self) -> float:
        if self.serving:
            return self.paddle_x
        return predict_landing(self.x, self.y, self.vx, self.vy)

    # ------------------------------------------------------------------- step
    def step(self, direction: int = 0) -> StepEvents:
        ev = StepEvents()
        if self.game_over:
            return ev
        self.steps += 1
        half = self.paddle_w / 2.0
        self.paddle_x = min(S.W - half, max(half, self.paddle_x + direction * S.PADDLE_SPEED))

        if self.serving:
            self.serving -= 1
            self.x = self.paddle_x
            if self.serving == 0:
                a = math.radians(self.rng.uniform(12.0, 35.0)) * self.rng.choice((-1.0, 1.0))
                sp = self.speed
                self.vx, self.vy = sp * math.sin(a), -sp * math.cos(a)
                ev.launched = True
            return ev

        r = S.BALL_R
        px, py = self.x, self.y
        nx, ny = px + self.vx, py + self.vy
        vx, vy = self.vx, self.vy

        # side walls and ceiling
        if nx < r:
            nx, vx = r + (r - nx), -vx
        elif nx > S.W - r:
            nx, vx = (S.W - r) - (nx - (S.W - r)), -vx
        if ny < r:
            ny, vy = r + (r - ny), -vy
            self.paddle_w = float(S.PADDLE_SMALL)

        # bricks
        if ny - r < S.BRICK_BOTTOM and ny + r > S.BRICK_TOP:
            hit = self._brick_hit(nx, ny)
            if hit >= 0:
                col, row = hit % S.BRICK_COLS, hit // S.BRICK_COLS
                left, top = col * S.BRICK_W, S.BRICK_TOP + row * S.BRICK_H
                if px + r <= left or px - r >= left + S.BRICK_W:
                    vx = -vx                                  # came from the side
                else:
                    vy = -vy
                nx, ny = px, py                               # step back; the next step moves away
                self.bricks[hit] = 0
                self.remaining -= 1
                pts = S.ROW_POINTS[row]
                self.score += pts
                self.bricks_broken += 1
                ev.points, ev.bricks = pts, 1
                if row < S.BOOST_ROWS and not self.boost:
                    self.boost = True
                    sp = math.hypot(vx, vy)
                    k = speed_for(self.hits, True) / sp if sp else 1.0
                    vx, vy = vx * k, vy * k

        # paddle
        top = S.PADDLE_Y
        if vy > 0 and py + r <= top + 1e-9 and ny + r >= top:
            frac = (top - r - py) / vy if vy else 0.0
            cx = px + vx * frac
            if abs(cx - self.paddle_x) <= half + r * 0.6:
                off = max(-1.0, min(1.0, (cx - self.paddle_x) / half))
                self.hits += 1
                sp = speed_for(self.hits, self.boost)
                a = math.radians(S.MAX_ANGLE_DEG) * off
                vx, vy = sp * math.sin(a), -sp * math.cos(a)
                nx, ny = cx, top - r
                ev.paddle_hit = True

        self.x, self.y, self.vx, self.vy = nx, ny, vx, vy

        if self.remaining == 0:                                # wall cleared: build a new one
            self.walls += 1
            ev.wall_cleared = True
            self._fill_wall()
            self._serve()
        elif ny - r > S.H:                                     # missed
            self.lives -= 1
            ev.life_lost = True
            if self.lives <= 0:
                self.game_over = True
            else:
                self._serve()
        return ev

    def _brick_hit(self, nx: float, ny: float) -> int:
        """Index of the brick the ball (centre nx, ny) overlaps, nearest one first, or -1."""
        r = S.BALL_R
        c0 = max(0, int((nx - r) // S.BRICK_W))
        c1 = min(S.BRICK_COLS - 1, int((nx + r) // S.BRICK_W))
        r0 = max(0, int((ny - r - S.BRICK_TOP) // S.BRICK_H))
        r1 = min(S.BRICK_ROWS - 1, int((ny + r - S.BRICK_TOP) // S.BRICK_H))
        best, best_d = -1, r * r
        for row in range(r0, r1 + 1):
            base = row * S.BRICK_COLS
            top = S.BRICK_TOP + row * S.BRICK_H
            for col in range(c0, c1 + 1):
                if not self.bricks[base + col]:
                    continue
                left = col * S.BRICK_W
                cx = min(max(nx, left), left + S.BRICK_W)
                cy = min(max(ny, top), top + S.BRICK_H)
                d = (nx - cx) ** 2 + (ny - cy) ** 2
                if d < best_d:
                    best, best_d = base + col, d
        return best
