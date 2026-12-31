"""Helpers shared by the tests. Nothing here needs TensorFlow or pygame."""
import hashlib
import random

import numpy as np

from rl.batch import Batch
from rl.learn_result import LearnResult
from rl.network_spec import NetworkSpec
from rl.q_agent import QAgent
from runner.action import Action
from runner.observation import ObservationBuilder


class ObservationBot:
    """Scripted player that only looks at the observation vector.

    It jumps shortly before a low obstacle, runs under the high drones and fast-falls after
    landing. Because it uses nothing but the observation, the very same bot can drive any
    implementation of the environment - which is how the refactor was checked against the
    original single-file code.
    """

    def __init__(self, noise: float = 0.0, seed: int = 0):
        self.noise = noise
        self.rng = random.Random(seed)

    def act(self, obs) -> int:
        if self.noise and self.rng.random() < self.noise:
            return self.rng.randrange(3)
        o = [float(x) for x in obs]             # plain floats: identical on every numpy version
        speed = 6.0 + o[4] * 7.0
        on_ground = o[3] > 0.5
        target = None
        for slot in range(2):
            base = 5 + 5 * slot
            if o[base] >= 1.0:                  # empty slot
                continue
            if o[base + 4] * 50.0 > 10.0:       # high drone: just run underneath it
                continue
            target = o[base] * 600.0
            break
        if on_ground:
            return int(Action.JUMP) if target is not None and 0 <= target < speed * 11 else 0
        if target is None or target > speed * 16:
            return int(Action.DUCK)             # fast-fall once the obstacle is behind us
        return int(Action.RUN)


def play_with_bot(env, seed: int, max_steps: int, noise: float = 0.03) -> dict:
    """Plays one episode; returns a small fingerprint of everything that happened."""
    obs = env.reset(seed=seed)
    bot = ObservationBot(noise, seed)
    digest = hashlib.sha1(obs.tobytes())
    total, steps, score, terminated = 0.0, 0, 0, False
    while steps < max_steps:
        obs, reward, terminated, truncated, info = env.step(bot.act(obs))
        digest.update(obs.tobytes())
        total += reward
        steps += 1
        score = info["score"]
        if terminated or truncated:
            break
    return {"steps": steps, "score": score, "reward": repr(total),
            "terminated": bool(terminated), "digest": digest.hexdigest()}


class LinearQAgent(QAgent):
    """A tiny numpy Q-learner (linear Q-function) so the training loop can be tested
    end to end without TensorFlow."""

    def __init__(self, spec: NetworkSpec = None, seed: int = 0):
        super().__init__(spec or NetworkSpec(ObservationBuilder.SIZE, Action.count(), [8]))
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
