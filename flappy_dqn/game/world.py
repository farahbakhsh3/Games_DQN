import random
from dataclasses import dataclass
from typing import List, Optional

from game import settings as S
from game.pipe import Pipe, Rect


@dataclass
class FrameResult:
    """What happened during one game frame."""

    passed: int         # pipes passed during this frame
    crashed: bool


def overlap(a: Rect, b: Rect) -> bool:
    """True when two (x, y, w, h) rectangles intersect (touching edges do not count)."""
    return a[0] < b[0] + b[2] and a[0] + a[2] > b[0] and a[1] < b[1] + b[3] and a[1] + a[3] > b[1]


class FlappyWorld:
    """Complete, headless game state. Used by both the human game and the RL environment.

    Everything random (start height, pipe heights) comes from one ``random.Random``, so the same
    seed always produces the same game.
    """

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.rng = random.Random(seed)
        self.y = S.START_Y + self.rng.uniform(-S.START_JITTER, S.START_JITTER)
        self.vy = 0.0
        self.score = 0                  # pipes passed
        self.frames = 0                 # frames played (animation clock)
        self.ground_offset = 0.0        # only used for drawing the scrolling ground
        self.dead = False
        self.pipes: List[Pipe] = [self._new_pipe(S.FIRST_PIPE_X)]

    def _new_pipe(self, x: float) -> Pipe:
        return Pipe(x, self.rng.uniform(S.GAP_CENTER_MIN, S.GAP_CENTER_MAX))

    # ------------------------------------------------------------------- bird
    def bird_rect(self) -> Rect:
        return (S.BIRD_X - S.HIT_W / 2, self.y - S.HIT_H / 2, S.HIT_W, S.HIT_H)

    def upcoming_pipes(self, count: int = 2) -> List[Pipe]:
        """The next ``count`` pipes the bird has not passed yet (nearest first)."""
        return [p for p in self.pipes if not p.passed][:count]

    # ------------------------------------------------------------------- step
    def advance(self, flap: bool) -> FrameResult:
        """Simulate one frame (1/60 s)."""
        self.frames += 1
        if flap:
            self.vy = S.FLAP_VELOCITY
        self.vy = min(self.vy + S.GRAVITY, S.MAX_FALL_SPEED)
        self.y += self.vy
        if self.y - S.HIT_H / 2 < 0:                    # the ceiling stops the bird, no crash
            self.y = S.HIT_H / 2
            self.vy = max(self.vy, 0.0)

        self.ground_offset = (self.ground_offset + S.PIPE_SPEED) % 24
        for pipe in self.pipes:
            pipe.x -= S.PIPE_SPEED
        self.pipes = [p for p in self.pipes if p.x > S.DESPAWN_X]
        if not self.pipes or self.pipes[-1].x <= S.SPAWN_X - S.PIPE_SPACING:
            self.pipes.append(self._new_pipe(S.SPAWN_X))

        passed = 0
        for pipe in self.pipes:
            if not pipe.passed and pipe.right < S.BIRD_X - S.HIT_W / 2:
                pipe.passed = True
                passed += 1
        self.score += passed

        bird = self.bird_rect()
        crashed = bird[1] + bird[3] >= S.GROUND_Y
        if not crashed:
            crashed = any(overlap(bird, p.top_rect()) or overlap(bird, p.bottom_rect())
                          for p in self.pipes)
        self.dead = crashed
        return FrameResult(passed, crashed)
