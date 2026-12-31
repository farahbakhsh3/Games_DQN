import math
from typing import Callable, Optional, Tuple

import numpy as np

from game import settings as S
from game.action import Action
from game.env_config import EnvConfig
from game.world import LunarWorld


def _clip(value: float, limit: float) -> float:
    return -limit if value < -limit else (limit if value > limit else value)


class LunarEnv:
    """Gym-like reinforcement-learning environment around LunarWorld.

    Actions : 0 = coast, 1 = rotate left, 2 = main engine, 3 = rotate right.
    Observation (13 floats, all roughly in [-2, 2]; "pad" = the landing pad):
        0  x offset to the pad centre / 10        1  height of the feet above the pad / 10
        2  vx / 4                                 3  vy / 4
        4  tilt / pi (+ = nose right)             5  angular velocity / 3
        6  height above the ground below / 10     7  same 2 units to the left (ground vs. hull)
        8  same 2 units to the right              9  1 if the lander is right above the pad
        look-ahead - where the lander would touch down if it stopped using its engines now:
        10 impact x offset to the pad centre / 10   11 impact vertical speed / 4
        12 time to impact / 6 (1 = more than 6 s)

    ``step`` returns ``(obs, reward, terminated, truncated, info)``. ``info["score"]`` is 0 unless
    the lander landed (then 75..100), ``info["landed"]`` / ``info["crashed"]`` say how it ended.
    ``terminated`` = touchdown, crash or lost, ``truncated`` = ``max_steps`` reached.
    """

    n_actions = Action.count()
    OBS_SIZE = 13

    def __init__(self, config: Optional[EnvConfig] = None, max_steps: int = 0,
                 seed: Optional[int] = None):
        self.config = config or EnvConfig()
        self.max_steps = int(max_steps)             # 0 = never truncate
        self.world = LunarWorld(seed)
        self.steps = 0                              # agent decisions taken
        self._potential = self._shaping()

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        self.world.reset(seed)
        self.steps = 0
        self._potential = self._shaping()
        return self.observe()

    def step(self, action: int, on_frame: Optional[Callable[["LunarEnv"], None]] = None
             ) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """Hold ``action`` for ``frame_skip`` physics frames. ``on_frame`` (optional) is called
        after every frame - used for rendering."""
        w, rewards = self.world, self.config.rewards
        fuel = (rewards.main_fuel if action == Action.MAIN else
                rewards.side_fuel if action in (Action.ROTATE_LEFT, Action.ROTATE_RIGHT) else 0.0)
        reward, terminated = 0.0, False
        for _ in range(max(1, int(self.config.frame_skip))):
            result = w.step(action)
            potential = self._shaping()
            reward += potential - self._potential - fuel - rewards.time_penalty
            self._potential = potential
            if on_frame is not None:
                on_frame(self)
            if result.done:
                terminated = True
                reward += rewards.land_reward if result.landed else -rewards.crash_penalty
                break
        self.steps += 1
        truncated = (not terminated) and self.max_steps > 0 and self.steps >= self.max_steps
        info = {"score": w.landing_score(), "landed": w.landed, "crashed": w.outcome == "crash",
                "reason": w.reason}
        return self.observe(), reward, terminated, truncated, info

    # ---------------------------------------------------------------- helpers
    def _shaping(self) -> float:
        w, r, t = self.world, self.config.rewards, self.world.terrain
        dist = math.hypot(w.x - t.pad_x, w.y + S.FOOT_Y - t.pad_y) / 10.0
        speed = math.hypot(w.vx, w.vy) / 5.0
        return -(r.dist_weight * dist + r.speed_weight * speed + r.angle_weight * abs(w.angle))

    def observe(self) -> np.ndarray:
        w, t = self.world, self.world.terrain
        px, py = t.pad_x, t.pad_y
        impact_x, impact_vy, impact_t = t.predict_impact(w.x, w.y, w.vx, w.vy)
        obs = np.empty(self.OBS_SIZE, np.float32)
        obs[0] = (w.x - px) / 10.0
        obs[1] = (w.y + S.FOOT_Y - py) / 10.0
        obs[2] = _clip(w.vx / 4.0, 2.0)
        obs[3] = _clip(w.vy / 4.0, 2.0)
        obs[4] = _clip(w.angle / math.pi, 2.0)
        obs[5] = _clip(w.angvel / S.MAX_ANGVEL, 2.0)
        obs[6] = _clip((w.y - t.height(w.x)) / 10.0, 2.0)
        obs[7] = _clip((w.y - t.height(w.x - 2.0)) / 10.0, 2.0)
        obs[8] = _clip((w.y - t.height(w.x + 2.0)) / 10.0, 2.0)
        obs[9] = 1.0 if t.on_pad(w.x) else 0.0
        obs[10] = _clip((impact_x - px) / 10.0, 2.0)
        obs[11] = _clip(impact_vy / 4.0, 2.0)
        obs[12] = impact_t / 6.0
        return obs
