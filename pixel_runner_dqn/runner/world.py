import random
from typing import List, Optional

from runner.constants import ACCELERATION, DESPAWN_X, MAX_SPEED, PLAYER_X, SCORE_FACTOR, START_SPEED
from runner.frame_result import FrameResult
from runner.obstacle import Obstacle
from runner.player import Player
from runner.spawner import ObstacleSpawner


class GameWorld:
    """Complete, headless game state. Used by both the human game and the RL environment.

    Per frame: optionally ``world.player.jump()``, then ``world.advance(duck_pressed)``.
    """

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)
        self.player = Player()
        self.spawner = ObstacleSpawner(self.rng)
        self.obstacles: List[Obstacle] = []
        self.reset()

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.rng.seed(seed)
        self.player.reset()
        self.spawner.reset()
        self.obstacles = []
        self.speed = START_SPEED
        self.score = 0.0
        self.frames = 0             # frames played (animation clock)
        self.crashed = False

    @property
    def score_int(self) -> int:
        return int(self.score)

    def ahead(self) -> List[Obstacle]:
        """Obstacles that have not fully passed the runner yet, nearest first."""
        return sorted((o for o in self.obstacles if o.right >= PLAYER_X), key=lambda o: o.x)

    def advance(self, duck_pressed: bool = False) -> FrameResult:
        """Simulate exactly one frame."""
        self.frames += 1
        self.player.update(duck_pressed)
        self.speed = min(MAX_SPEED, self.speed + ACCELERATION)
        self.score += self.speed * SCORE_FACTOR

        for obstacle in self.obstacles:
            obstacle.update(self.speed)
        self.obstacles = [o for o in self.obstacles if o.x > DESPAWN_X]

        spawned = self.spawner.update(self.speed, self.score)
        if spawned is not None:
            self.obstacles.append(spawned)

        player_box = self.player.hitbox()
        passed, crashed = 0, False
        for obstacle in self.obstacles:
            if not obstacle.passed and obstacle.right < PLAYER_X:
                obstacle.passed = True
                passed += 1
            if player_box.intersects(obstacle.hitbox()):
                crashed = True
        self.crashed = self.crashed or crashed
        return FrameResult(passed, crashed)
