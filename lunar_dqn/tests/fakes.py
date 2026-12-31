"""Helpers shared by the tests. Nothing here needs TensorFlow or pygame."""
import math

import numpy as np

from game.action import Action
from game.env import LunarEnv
from learning.batch import Batch
from learning.learn_result import LearnResult
from learning.network_spec import NetworkSpec
from learning.q_agent import QAgent


class ObservationBot:
    """Scripted pilot that only looks at the observation vector.

    It flies over the pad at a safe height, then brakes to a soft touchdown, steering the tilt
    with a small PD controller. Because it uses nothing but the observation, it also proves that
    the 13 numbers contain everything needed to land.
    """

    def __init__(self, hover=6.0, tol=0.7, floor=2.5, vmax=2.5, ah=0.5, desc=1.3, ka=0.35,
                 kp=6.0, kd=1.5, threshold=0.5):
        self.p = dict(hover=hover, tol=tol, floor=floor, vmax=vmax, ah=ah, desc=desc, ka=ka, kp=kp,
                      kd=kd, th=threshold)

    def act(self, obs) -> int:
        k = self.p
        dx, h = obs[0] * 10.0, obs[1] * 10.0              # offset to the pad, height of the feet
        vx, vy = obs[2] * 4.0, obs[3] * 4.0
        angle, angvel = obs[4] * math.pi, obs[5] * 3.0
        aligned = abs(dx) < k["tol"] and abs(vx) < 0.7
        if not aligned and h > k["floor"]:
            vy_wanted = max(-2.0, min(1.0, -0.6 * (h - k["hover"])))
        else:
            vy_wanted = -max(0.5, math.sqrt(2.0 * k["desc"] * max(h, 0.0)))
        vx_wanted = -math.copysign(min(k["vmax"], math.sqrt(2.0 * k["ah"] * abs(dx))), dx)
        limit = 0.35 if h > 3.0 else 0.12
        angle_wanted = max(-limit, min(limit, k["ka"] * (vx_wanted - vx)))
        u = k["kp"] * (angle_wanted - angle) - k["kd"] * angvel
        if u > k["th"]:
            return int(Action.ROTATE_RIGHT)
        if u < -k["th"]:
            return int(Action.ROTATE_LEFT)
        if vy < vy_wanted and abs(angle) < 0.6:
            return int(Action.MAIN)
        return int(Action.NOOP)


def play_with_bot(env, seed: int, max_steps: int, bot=None) -> dict:
    """Plays one flight with the bot; returns what happened."""
    bot = bot or ObservationBot()
    obs = env.reset(seed=seed)
    total, steps, info, terminated = 0.0, 0, {"score": 0.0, "landed": False, "crashed": False,
                                              "reason": ""}, False
    while steps < max_steps:
        obs, reward, terminated, truncated, info = env.step(bot.act(obs))
        total += reward
        steps += 1
        if terminated or truncated:
            break
    return {"steps": steps, "score": info["score"], "reward": total, "landed": info["landed"],
            "crashed": info["crashed"], "reason": info["reason"]}


class LinearQAgent(QAgent):
    """A tiny numpy Q-learner (linear Q-function) so the training loop can be tested
    end to end without TensorFlow."""

    def __init__(self, spec: NetworkSpec = None, seed: int = 0):
        super().__init__(spec or NetworkSpec(LunarEnv.OBS_SIZE, Action.count(), [8]))
        rng = np.random.default_rng(seed)
        self.w = (rng.normal(size=(self.spec.obs_dim, self.spec.n_actions)) * 0.01
                  ).astype(np.float32)
        self.lr = 1e-3
        self.learn_calls = 0
        self.lr_history = []

    def q_values(self, obs_batch) -> np.ndarray:
        return np.asarray(obs_batch, np.float32) @ self.w

    def learn(self, batch: Batch) -> LearnResult:
        self.learn_calls += 1
        rows = np.arange(len(batch.act))
        q = (batch.obs @ self.w)[rows, batch.act]
        q_next = (batch.next_obs @ self.w).max(axis=1)
        td = batch.rew + batch.disc * (1.0 - batch.done) * q_next - q
        grad = np.zeros_like(self.w)
        np.add.at(grad.T, batch.act, (-(batch.weights * td))[:, None] * batch.obs)
        self.w -= self.lr * grad / len(td)
        return LearnResult(float(np.mean(td ** 2)), float(q.mean()), np.abs(td))

    def set_learning_rate(self, lr: float) -> None:
        self.lr = lr
        self.lr_history.append(lr)

    def get_weights(self):
        return [self.w.copy()]

    def set_weights(self, weights) -> None:
        self.w = np.array(weights[0], np.float32)
