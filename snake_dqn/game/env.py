from typing import Optional, Tuple

import numpy as np

from game.action import Action, VECTORS, turn
from game.env_config import EnvConfig
from game.world import SnakeWorld


class SnakeEnv:
    """Gym-like reinforcement-learning environment around SnakeWorld.

    Actions (relative to the heading): 0 = straight, 1 = turn left, 2 = turn right.

    Observation (25 floats, egocentric - everything is seen from the snake's head, so the same
    network plays any board size). "move k" = straight / left / right:
        0-2    danger: is the cell of move k deadly right now (0 or 1)
        3-5    distance to the first obstacle along move k (cells / board side)
        6-7    food offset: forward and to-the-right of the head (cells / board side)
        8-10   room after move k: cells reachable (BFS that knows the tail keeps moving) / board cells
        11-13  shortest safe path to the food after move k, in moves / (2 x board side);
               1.0 if the food cannot be reached
        14-16  1 if the food can be reached after move k, else 0
        17-19  1 if the snake's own tail can be reached after move k (an escape route), else 0
        20-22  look-ahead: after move k and then eating the food along a shortest path, can the
               snake still reach its tail? (1 = safe meal, 0 = would trap itself / no path)
        23     snake length / board cells
        24     hunger: moves since the last meal / starvation limit

    ``step`` returns ``(obs, reward, terminated, truncated, info)``; ``info["score"]`` is the
    food eaten. ``terminated`` = died or won, ``truncated`` = ``max_steps`` reached.
    """

    n_actions = Action.count()
    OBS_SIZE = 25

    def __init__(self, config: Optional[EnvConfig] = None, max_steps: int = 0,
                 seed: Optional[int] = None):
        self.config = config or EnvConfig()
        self.max_steps = int(max_steps)             # 0 = never truncate
        self.world = SnakeWorld(self.config.grid_size, seed=seed,
                                starve_factor=self.config.starve_factor)
        self.steps = 0                              # agent decisions taken

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        self.world.reset(seed)
        self.steps = 0
        return self.observe()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        w, rewards = self.world, self.config.rewards
        before = self._food_distance()
        result = w.advance(action)
        reward = 0.0
        if result.died:
            reward = -rewards.death_penalty
        elif result.ate:
            reward = rewards.eat_reward
        elif rewards.approach_reward:
            reward = rewards.approach_reward * (before - self._food_distance())
        self.steps += 1
        terminated = result.died or result.won
        truncated = (not terminated) and self.max_steps > 0 and self.steps >= self.max_steps
        return (self.observe(), reward, terminated, truncated,
                {"score": w.score, "reason": w.reason, "won": w.won})

    def _food_distance(self) -> int:
        w = self.world
        if w.food is None:
            return 0
        return abs(w.food[0] - w.head[0]) + abs(w.food[1] - w.head[1])

    def observe(self) -> np.ndarray:
        w = self.world
        cells = w.cols * w.rows
        side = float(max(w.cols, w.rows))
        obs = np.zeros(self.OBS_SIZE, np.float32)
        hx, hy = w.head
        for k, action in enumerate(Action):
            vx, vy = VECTORS[int(turn(w.direction, action))]
            cell = (hx + vx, hy + vy)
            blocked = w.is_blocked(cell)
            obs[k] = 1.0 if blocked else 0.0
            distance, ray = 1, cell
            while not w.is_blocked(ray):
                distance += 1
                ray = (ray[0] + vx, ray[1] + vy)
            obs[3 + k] = distance / side
            obs[11 + k] = 1.0                       # "food unreachable" until proven otherwise
            if not blocked:
                area, food_distance, tail_reachable = w.search(cell)
                obs[8 + k] = area / cells
                if food_distance is not None:
                    obs[11 + k] = min(food_distance, 2 * side) / (2 * side)
                    obs[14 + k] = 1.0
                obs[17 + k] = 1.0 if tail_reachable else 0.0
                if food_distance is not None and w.safe_after_eating(cell):
                    obs[20 + k] = 1.0
        if w.food is not None:
            dx, dy = w.food[0] - hx, w.food[1] - hy
            fx, fy = VECTORS[int(w.direction)]
            rx, ry = VECTORS[(int(w.direction) + 1) % 4]
            obs[6] = (dx * fx + dy * fy) / side
            obs[7] = (dx * rx + dy * ry) / side
        obs[23] = w.length / cells
        obs[24] = min(w.hunger / w.starve_limit, 1.0)
        return obs
