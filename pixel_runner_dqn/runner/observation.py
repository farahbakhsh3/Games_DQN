import numpy as np

from runner.constants import GROUND, JUMP_VELOCITY, MAX_SPEED, PLAYER_X, START_SPEED, WIDTH
from runner.player import Player
from runner.world import GameWorld


class ObservationBuilder:
    """Turns a GameWorld into the agent's 15-number observation (roughly in [-1, 1]).

    [0..4]   runner: height, vertical speed, ducking, on_ground, game speed
    [5..9]   nearest obstacle ahead  : distance, time-to-contact, width, height, altitude
    [10..14] second obstacle ahead   : same five numbers
    """

    OBSTACLE_SLOTS = 2
    SIZE = 5 + 5 * OBSTACLE_SLOTS
    MAX_JUMP_HEIGHT = 92.0

    def build(self, world: GameWorld) -> np.ndarray:
        obs = np.zeros(self.SIZE, np.float32)
        p = world.player
        obs[0] = (GROUND - p.y) / self.MAX_JUMP_HEIGHT
        obs[1] = p.velocity / abs(JUMP_VELOCITY)
        obs[2] = 1.0 if p.ducking else 0.0
        obs[3] = 1.0 if p.on_ground else 0.0
        obs[4] = (world.speed - START_SPEED) / (MAX_SPEED - START_SPEED)

        ahead = world.ahead()
        for k in range(self.OBSTACLE_SLOTS):
            base = 5 + 5 * k
            if k < len(ahead):
                ob = ahead[k]
                dx = ob.x - (PLAYER_X + Player.RUN_SIZE[0])
                obs[base] = dx / WIDTH
                obs[base + 1] = min(1.0, max(-0.5, dx / world.speed / 100.0))
                obs[base + 2] = ob.kind.width / 60.0
                obs[base + 3] = ob.kind.height / 35.0
                obs[base + 4] = (GROUND - ob.bottom) / 50.0
            else:                      # nothing there: "far away"
                obs[base] = 1.0
                obs[base + 1] = 1.0
        return obs
