from typing import Callable, Optional, Tuple

import numpy as np

from game import settings as S
from game.action import Action
from game.env_config import EnvConfig
from game.world import FlappyWorld


class FlappyEnv:
    """Gym-like reinforcement-learning environment around FlappyWorld.

    Actions : 0 = do nothing, 1 = flap.
    Observation (6 floats, roughly in [-1.5, 1.5]):
        bird height, bird vertical speed,
        then for each of the next 2 pipes: horizontal distance to it, vertical offset of its gap.

    ``step`` returns ``(obs, reward, terminated, truncated, info)``; ``info["score"]`` is the
    number of pipes passed. ``terminated`` = crash, ``truncated`` = ``max_steps`` reached.
    """

    n_actions = Action.count()
    OBS_SIZE = 6
    DX_SCALE = 250.0
    DY_SCALE = 250.0

    def __init__(self, config: Optional[EnvConfig] = None, max_steps: int = 0,
                 seed: Optional[int] = None):
        self.config = config or EnvConfig()
        self.max_steps = int(max_steps)             # 0 = never truncate
        self.world = FlappyWorld(seed)
        self.steps = 0                              # agent decisions taken

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        self.world.reset(seed)
        self.steps = 0
        return self.observe()

    def step(self, action: int, on_frame: Optional[Callable[["FlappyEnv"], None]] = None
             ) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """Apply ``action`` for ``frame_skip`` game frames (a flap happens on the first one).

        ``on_frame`` (optional) is called after every simulated frame - used for rendering.
        """
        rewards = self.config.rewards
        reward, terminated = 0.0, False
        for i in range(max(1, int(self.config.frame_skip))):
            flap = i == 0 and action == Action.FLAP
            if flap:
                reward -= rewards.flap_penalty
            result = self.world.advance(flap)
            reward += rewards.frame_reward(result.passed)
            if on_frame is not None:
                on_frame(self)
            if result.crashed:
                terminated = True
                reward -= rewards.death_penalty
                break
        self.steps += 1
        truncated = (not terminated) and self.max_steps > 0 and self.steps >= self.max_steps
        return self.observe(), reward, terminated, truncated, {"score": self.world.score}

    def observe(self) -> np.ndarray:
        w = self.world
        obs = np.zeros(self.OBS_SIZE, np.float32)
        obs[0] = (w.y - S.GROUND_Y / 2) / (S.GROUND_Y / 2)
        obs[1] = w.vy / S.MAX_FALL_SPEED
        front = S.BIRD_X + S.HIT_W / 2
        pipes = w.upcoming_pipes(2)
        for k in range(2):
            base = 2 + 2 * k
            if k < len(pipes):
                obs[base] = (pipes[k].x - front) / self.DX_SCALE
                obs[base + 1] = (pipes[k].gap_center - w.y) / self.DY_SCALE
            else:
                obs[base] = 1.0                     # nothing there yet
        return obs
