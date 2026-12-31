import random
from typing import List, Optional, Tuple

from runner.cloud import Cloud
from runner.constants import WIDTH


class Scenery:
    """Purely decorative background: clouds and ground bumps. No pygame needed."""

    CLOUD_START_X = (100, 350, 520)
    CLOUD_Y_RANGE = (20, 70)
    BUMP_COUNT = 25

    def __init__(self, rng: Optional[random.Random] = None):
        self.rng = rng or random.Random()
        self.clouds: List[Cloud] = [Cloud(x, self._cloud_y()) for x in self.CLOUD_START_X]
        self.bumps: List[Tuple[int, int]] = [
            (self.rng.randint(0, WIDTH), self.rng.randint(2, 6)) for _ in range(self.BUMP_COUNT)]
        self.ground_offset = 0.0

    def _cloud_y(self) -> int:
        return self.rng.randint(*self.CLOUD_Y_RANGE)

    def update(self, speed: float) -> None:
        for cloud in self.clouds:
            cloud.update(speed)
        if self.clouds[0].x < -50:
            self.clouds.pop(0)
            self.clouds.append(Cloud(WIDTH + self.rng.randint(0, 100), self._cloud_y()))
        self.ground_offset = (self.ground_offset + speed) % WIDTH
