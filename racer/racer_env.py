"""Gym-style wrapper around RacerGame (feature observations, shaped reward)."""
import numpy as np
from racer_game import RacerGame, ACTIONS, VMAX

N_ACTIONS = len(ACTIONS)


class RacerEnv:
    n_actions = N_ACTIONS

    def __init__(self, frame_skip=4, max_steps=3000, seed=None):
        self.frame_skip = frame_skip
        self.max_steps = max_steps
        self.game = RacerGame(seed)
        self.obs_dim = len(self.game.observe())
        self.steps = 0
        self.stats = {}

    def reset(self, seed=None):
        self.game.reset(seed)
        self.steps = 0
        self.stats = dict(passed=0, overtaken=0, crashes=0, days=0)
        return self.game.observe()

    def step(self, action):
        g = self.game
        r = 0.0
        done = False
        for _ in range(self.frame_skip):
            ev = g.step(int(action))
            r += 1.0 * ev["passed"] - 0.7 * ev["overtaken"]
            r += 0.004 * g.speed / VMAX
            if ev["crashed"]:
                r -= 3.0
                self.stats["crashes"] += 1
            if abs(g.p) > 1.02:
                r -= 0.02
            if ev["quota_met"]:
                r += 20.0
            if ev["day_complete"]:
                r += 50.0
                self.stats["days"] += 1
            if ev["game_over"]:
                r -= 30.0
                done = True
            self.stats["passed"] += ev["passed"]
            self.stats["overtaken"] += ev["overtaken"]
            if done:
                break
        self.steps += 1
        truncated = self.steps >= self.max_steps
        info = dict(self.stats, day=g.day, quota=g.quota, odo=g.odo, speed=g.speed,
                    score=self.stats["passed"] - self.stats["overtaken"] + 100 * self.stats["days"],
                    truncated=truncated)
        return g.observe(), r, done or truncated, info

    def render(self):
        return self.game.render()
