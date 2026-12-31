from typing import Optional

import pygame

from runner.obstacle import Obstacle
from runner.obstacle_kind import CRATE_1, CRATE_2, CRATE_3, DRONE, TALL
from runner.player import Player
from runner.sprite_data import AIR_FRAME, DRONE_FRAMES, DUCK_FRAMES, RUN_FRAMES
from runner.sprites import SpriteFactory


class SpriteSet:
    """All images of the game plus the logic that picks the right animation frame."""

    RUN_FRAME_TICKS = 6         # frames per running-animation step
    OBSTACLE_FRAME_TICKS = 8    # frames per drone wing flap

    def __init__(self, factory: Optional[SpriteFactory] = None):
        f = factory or SpriteFactory()
        self.run = [f.from_rows(rows) for rows in RUN_FRAMES]
        self.air = f.from_rows(AIR_FRAME)
        self.duck = [f.from_rows(rows) for rows in DUCK_FRAMES]
        self.obstacles = {
            CRATE_1.name: [f.crate(1)],
            CRATE_2.name: [f.crate(2)],
            CRATE_3.name: [f.crate(3)],
            TALL.name: [f.tall_crate()],
            DRONE.name: [f.from_rows(rows) for rows in DRONE_FRAMES],
        }

    def player_image(self, player: Player, frames: int) -> pygame.Surface:
        step = (frames // self.RUN_FRAME_TICKS) % 2
        if not player.on_ground:
            return self.air
        return self.duck[step] if player.ducking else self.run[step]

    def obstacle_image(self, obstacle: Obstacle) -> pygame.Surface:
        images = self.obstacles[obstacle.kind.name]
        return images[(obstacle.age // self.OBSTACLE_FRAME_TICKS) % len(images)]
