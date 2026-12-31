import random
from typing import Callable, Optional, Tuple

import numpy as np

from game import settings as S
from game.action import Action
from game.env_config import EnvConfig
from game.world import RaceWorld

BAND_OFFSETS = (-3.0, 0.0, 3.0)          # "what if I moved one lane left / stayed / went right"
CURVE_LOOKAHEAD = (10.0, 40.0, 80.0, 120.0)
BEHIND_RANGE = 30.0


def _clip(value: float, low: float, high: float) -> float:
    return low if value < low else (high if value > high else value)


class RaceEnv:
    """Gym-like reinforcement-learning environment around RaceWorld.

    Actions : 9 = steering (left / straight / right) x pedal (gas / coast / brake), see Action.
    Observation (31 floats, all roughly in [-1, 1]); a driver only sees cars and bends within the
    visibility of the current weather (fog, night, snow ...), farther things read as "nothing":
        0  speed / max speed                    1  x position / road half width
        2  1 if on the grass                    3  seconds of spinning left after a crash / 1.2
        4  1 if invulnerable after a crash      5  cars still to overtake in this stage / quota
        6  time left in the stage / 60 s        7  visibility (weather)
        8  stage / number of stages
        9-12   road curvature ahead (10, 40, 80, 120 m), in units of the sharpest bend
        13-24  for each of the 4 lanes, left to right:  distance to the nearest car ahead / view,
               its speed relative to yours / max, and the distance of the nearest car behind / 30 m
        25-27  look-ahead: distance to the nearest car ahead that you would hit if you stayed
               in your lane / moved 3 m left / moved 3 m right (index order: left, here, right)
        28-30  ... and the time to collision with it, / 5 s
    ``step`` returns ``(obs, reward, terminated, truncated, info)``; ``info["score"]`` is the number
    of cars overtaken (net) in the race, ``info["stage"]`` the stage reached.
    ``terminated`` = game over or race finished, ``truncated`` = ``max_steps`` reached.
    """

    n_actions = Action.count()
    OBS_SIZE = 31

    def __init__(self, config: Optional[EnvConfig] = None, max_steps: int = 0,
                 seed: Optional[int] = None):
        self.config = config or EnvConfig()
        self.max_steps = int(max_steps)             # 0 = never truncate
        self.rng = random.Random(seed)
        self.world = RaceWorld(seed, self.config.stages, self._pick_stage())
        self.steps = 0                              # agent decisions taken
        self._history: list = []                    # newest observation first

    def _pick_stage(self) -> int:
        c = self.config
        return self.rng.randint(c.start_stage_min, max(c.start_stage_min, c.start_stage_max))

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = random.Random(seed ^ 0x5EED)
        self.world.reset(seed, self._pick_stage())
        self.steps = 0
        self._history = []
        return self._stacked(self.observe())

    def step(self, action: int, on_frame: Optional[Callable[["RaceEnv"], None]] = None
             ) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """Hold ``action`` for ``frame_skip`` physics frames. ``on_frame`` (optional) is called
        after every frame - used for rendering."""
        w, r = self.world, self.config.rewards
        reward, terminated = 0.0, False
        for _ in range(max(1, int(self.config.frame_skip))):
            result = w.step_action(action)
            reward += r.overtake_reward * (result.overtaken - result.passed_by)
            if result.crashed:
                reward -= r.crash_penalty
            if result.stage_cleared:
                reward += r.stage_bonus
            if on_frame is not None:
                on_frame(self)
            if result.done:
                terminated = True
                reward += r.finish_bonus if result.finished else -r.game_over_penalty
                break
        reward += r.speed_reward * w.v / S.MAX_SPEED - (r.offroad_penalty if w.offroad else 0.0)
        self.steps += 1
        truncated = (not terminated) and self.max_steps > 0 and self.steps >= self.max_steps
        info = {"score": w.score, "stage": w.stage, "finished": w.finished,
                "game_over": w.outcome == "game over", "crashes": w.crashes,
                "overtakes": w.overtakes, "passed_by": w.passed_by}
        return self._stacked(self.observe()), reward, terminated, truncated, info

    # ------------------------------------------------------------ observation
    @property
    def obs_size(self) -> int:
        return self.OBS_SIZE * max(1, int(self.config.stack))

    def _stacked(self, obs: np.ndarray) -> np.ndarray:
        n = max(1, int(self.config.stack))
        if n == 1:
            return obs
        if not self._history:
            self._history = [obs] * n
        else:
            self._history = [obs] + self._history[:n - 1]
        return np.concatenate(self._history)

    def observe(self) -> np.ndarray:
        w = self.world
        weather = w.weather
        view = w.view_range
        obs = np.zeros(self.OBS_SIZE, np.float32)
        obs[0] = w.v / S.MAX_SPEED
        obs[1] = _clip(w.x / S.ROAD_HALF, -1.5, 1.5)
        obs[2] = 1.0 if w.offroad else 0.0
        obs[3] = w.recover / S.RECOVER_TIME
        obs[4] = 1.0 if w.invulnerable > 0 else 0.0
        obs[5] = (w.quota - w.progress) / w.quota
        obs[6] = _clip(w.stage_time / S.STAGE_TIME, 0.0, 1.0)
        obs[7] = weather.visibility
        obs[8] = w.stage / w.stages
        for i, ahead in enumerate(CURVE_LOOKAHEAD):
            obs[9 + i] = w.curvature(w.s + ahead) if ahead <= view else 0.0
        # the nearest car ahead / behind in every lane
        for lane in range(S.LANES):
            base = 13 + 3 * lane
            obs[base] = 1.0
            obs[base + 2] = 1.0
        for car in w.cars:
            gap = car.s - w.s
            base = 13 + 3 * car.lane
            if gap > -S.CAR_LENGTH:
                if gap <= view and (gap - S.CAR_LENGTH) / view < obs[base]:
                    obs[base] = _clip((gap - S.CAR_LENGTH) / view, 0.0, 1.0)
                    obs[base + 1] = _clip((car.v - w.v) / S.MAX_SPEED, -1.0, 1.0)
            elif -gap - S.CAR_LENGTH <= BEHIND_RANGE:
                obs[base + 2] = min(obs[base + 2], _clip((-gap - S.CAR_LENGTH) / BEHIND_RANGE, 0.0, 1.0))
        # look-ahead: what would I hit in my lane / one lane to the left / to the right?
        for k, offset in enumerate(BAND_OFFSETS):
            nearest, closing = None, 0.0
            for car in w.cars:
                gap = car.s - w.s
                if (-S.CAR_LENGTH < gap <= view and abs(car.x - (w.x + offset)) < 2 * S.CAR_HALF_WIDTH
                        and (nearest is None or gap < nearest)):
                    nearest, closing = gap, w.v - car.v
            if nearest is None:
                obs[25 + k], obs[28 + k] = 1.0, 1.0
            else:
                distance = max(nearest - S.CAR_LENGTH, 0.0)
                obs[25 + k] = _clip(distance / view, 0.0, 1.0)
                obs[28 + k] = _clip(distance / closing, 0.0, 5.0) / 5.0 if closing > 0.5 else 1.0
        return obs
