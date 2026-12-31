import math
import random
from typing import NamedTuple, Optional

from game import settings as S
from game.action import Action
from game.terrain import Terrain


class FrameResult(NamedTuple):
    done: bool
    landed: bool
    crashed: bool


class LunarWorld:
    """The rules of the game: physics, terrain, touchdown (no pygame, no learning).

    The lander has a main engine (thrust along its up axis) and two rotation thrusters.
    ``angle`` is positive when the nose points to the right (clockwise). The flight ends the
    moment a foot or the hull touches the ground, or the lander leaves the world.
    """

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)
        self.terrain: Terrain = Terrain.generate(self.rng)
        self.x = self.y = self.vx = self.vy = self.angle = self.angvel = 0.0
        self.frames = 0
        self.main_on = self.left_on = self.right_on = False
        self.outcome = ""               # "", "landed" or "crash"
        self.reason = ""                # why: "hard", "tilted", "off-pad", "hull", "out"
        self.touch = (0.0, 0.0, 0.0, 0.0)           # vx, vy, angle, x at the moment of touchdown
        self.fuel_used = 0.0            # engine-frames: main counts 1, a rotation thruster 0.1
        self.reset(seed)

    # ------------------------------------------------------------------ setup
    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.rng = random.Random(seed)
        self.terrain = Terrain.generate(self.rng)
        r = self.rng
        self.x = r.uniform(S.START_X_MARGIN, S.WIDTH - S.START_X_MARGIN)
        self.y = S.START_Y
        self.vx = r.uniform(-S.START_VX, S.START_VX)
        self.vy = r.uniform(-S.START_VY, 0.0)
        self.angle = r.uniform(-S.START_ANGLE, S.START_ANGLE)
        self.angvel = r.uniform(-S.START_ANGVEL, S.START_ANGVEL)
        self.frames = 0
        self.main_on = self.left_on = self.right_on = False
        self.outcome = self.reason = ""
        self.touch = (0.0, 0.0, 0.0, 0.0)
        self.fuel_used = 0.0

    # ---------------------------------------------------------------- queries
    @property
    def done(self) -> bool:
        return self.outcome != ""

    @property
    def landed(self) -> bool:
        return self.outcome == "landed"

    def feet(self):
        """World positions of the left and right foot."""
        s, c = math.sin(self.angle), math.cos(self.angle)
        out = []
        for lx in (-S.FOOT_X, S.FOOT_X):
            out.append((self.x + lx * c + S.FOOT_Y * s, self.y - lx * s + S.FOOT_Y * c))
        return out

    def height_above_ground(self) -> float:
        return self.y - self.terrain.height(self.x)

    def landing_score(self) -> float:
        """0 unless landed; otherwise 75..100 (gentler, straighter, more central = higher)."""
        if not self.landed:
            return 0.0
        vx, vy, angle, x = self.touch
        half = max(S.PAD_WIDTH / 2.0, 1e-9)
        penalty = (10.0 * min(abs(vy) / S.MAX_LAND_VY, 1.0) + 5.0 * min(abs(vx) / S.MAX_LAND_VX, 1.0)
                   + 5.0 * min(abs(angle) / S.MAX_LAND_ANGLE, 1.0)
                   + 5.0 * min(abs(x - self.terrain.pad_x) / half, 1.0))
        return 100.0 - penalty

    # ------------------------------------------------------------------- step
    def step(self, action: int) -> FrameResult:
        """Advance one physics frame with one discrete thruster command (see ``Action``)."""
        a = int(action)
        return self.apply(a == Action.MAIN, a == Action.ROTATE_LEFT, a == Action.ROTATE_RIGHT)

    def apply(self, main: bool, left: bool, right: bool) -> FrameResult:
        """Advance one physics frame with any combination of thrusters (used by the human)."""
        if self.done:
            return FrameResult(True, self.landed, self.outcome == "crash")
        self.main_on, self.left_on, self.right_on = bool(main), bool(left), bool(right)
        dt = S.DT
        ax, ay = 0.0, -S.GRAVITY
        if self.main_on:
            ax += S.MAIN_ACCEL * math.sin(self.angle)
            ay += S.MAIN_ACCEL * math.cos(self.angle)
            self.fuel_used += 1.0
        torque = (S.ROT_ACCEL if self.right_on else 0.0) - (S.ROT_ACCEL if self.left_on else 0.0)
        self.fuel_used += 0.1 * (int(self.left_on) + int(self.right_on))
        self.angvel = max(-S.MAX_ANGVEL, min(S.MAX_ANGVEL, self.angvel + torque * dt))
        self.angle += self.angvel * dt
        self.vx += ax * dt
        self.vy += ay * dt
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.frames += 1
        return self._check_contact()

    def _check_contact(self) -> FrameResult:
        t = self.terrain
        if self.x < 0.0 or self.x > S.WIDTH or self.y > S.CEILING:
            return self._finish("crash", "out")
        feet = self.feet()
        touching = any(fy <= t.height(fx) for fx, fy in feet)
        hull = self.y - t.height(self.x) <= S.HULL_RADIUS
        if not (touching or hull):
            return FrameResult(False, False, False)
        self.touch = (self.vx, self.vy, self.angle, self.x)
        if hull and not touching:
            return self._finish("crash", "hull")
        if not all(t.on_pad(fx) for fx, _ in feet):
            return self._finish("crash", "off-pad")
        if abs(self.angle) > S.MAX_LAND_ANGLE:
            return self._finish("crash", "tilted")
        if abs(self.vy) > S.MAX_LAND_VY or abs(self.vx) > S.MAX_LAND_VX:
            return self._finish("crash", "hard")
        return self._finish("landed", "")

    def _finish(self, outcome: str, reason: str) -> FrameResult:
        self.outcome, self.reason = outcome, reason
        self.main_on = self.left_on = self.right_on = False
        return FrameResult(True, outcome == "landed", outcome == "crash")
