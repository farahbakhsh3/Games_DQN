from typing import Callable, Optional, Tuple

import numpy as np

from runner.action import Action
from runner.env_config import EnvConfig
from runner.observation import ObservationBuilder
from runner.world import GameWorld


class RunnerEnv:
    """Gym-like reinforcement-learning environment around GameWorld.

    ``step`` returns ``(obs, reward, terminated, truncated, info)``; ``info["score"]`` is the
    game score. ``terminated`` = crash, ``truncated`` = ``max_steps`` reached.
    """

    n_actions = Action.count()
    obs_dim = ObservationBuilder.SIZE

    def __init__(self, config: Optional[EnvConfig] = None, max_steps: int = 0,
                 seed: Optional[int] = None):
        self.config = config or EnvConfig()
        self.max_steps = int(max_steps)             # 0 = never truncate
        self.world = GameWorld(seed)
        self.observer = ObservationBuilder()
        self.steps = 0                              # agent decisions taken

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        self.world.reset(seed)
        self.steps = 0
        return self.observer.build(self.world)

    def step(self, action: int, on_frame: Optional[Callable[["RunnerEnv"], None]] = None
             ) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """Apply ``action`` for ``frame_skip`` game frames.

        ``on_frame`` (optional) is called after every simulated frame - used for rendering.
        """
        rewards = self.config.rewards
        world = self.world
        reward, terminated = 0.0, False
        for i in range(max(1, int(self.config.frame_skip))):
            if i == 0 and action == Action.JUMP and world.player.jump():
                reward -= rewards.jump_penalty
            result = world.advance(duck_pressed=(action == Action.DUCK))
            reward += rewards.frame_reward(result.passed)
            if on_frame is not None:
                on_frame(self)
            if result.crashed:
                terminated = True
                reward -= rewards.death_penalty
                break
        self.steps += 1
        truncated = (not terminated) and self.max_steps > 0 and self.steps >= self.max_steps
        return self.observer.build(world), reward, terminated, truncated, {"score": world.score_int}
