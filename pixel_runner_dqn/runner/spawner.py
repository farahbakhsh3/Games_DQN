import random
from typing import Optional

from runner.constants import (DRONE_HEIGHTS, DRONE_MIN_SCORE, DRONE_PROBABILITY, GAP_MAX_BASE,
                              GAP_MAX_PER_SPEED, GAP_MIN_BASE, GAP_MIN_PER_SPEED, GROUND, SPAWN_X)
from runner.obstacle import Obstacle
from runner.obstacle_kind import DRONE, GROUND_KINDS


class ObstacleSpawner:
    """Decides when and which obstacle appears (gap grows with the game speed)."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.reset()

    def reset(self) -> None:
        self.distance_left = 0.0

    def update(self, speed: float, score: float) -> Optional[Obstacle]:
        """Call once per frame; returns a new obstacle when it is time for one."""
        self.distance_left -= speed
        if self.distance_left > 0:
            return None
        if score > DRONE_MIN_SCORE and self.rng.random() < DRONE_PROBABILITY:
            obstacle = Obstacle(DRONE, SPAWN_X, self.rng.choice(DRONE_HEIGHTS))
        else:
            obstacle = Obstacle(self.rng.choice(GROUND_KINDS), SPAWN_X, GROUND)
        self.distance_left = self.rng.randint(int(GAP_MIN_BASE + speed * GAP_MIN_PER_SPEED),
                                              int(GAP_MAX_BASE + speed * GAP_MAX_PER_SPEED))
        return obstacle
