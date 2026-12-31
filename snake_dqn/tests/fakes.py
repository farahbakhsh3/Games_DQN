"""Helpers shared by the tests. Nothing here needs TensorFlow or pygame."""
import numpy as np

from game.action import Action
from game.env import SnakeEnv
from game.masking import allowed_actions
from learning.batch import Batch
from learning.learn_result import LearnResult
from learning.network_spec import NetworkSpec
from learning.q_agent import QAgent


class ObservationBot:
    """Scripted player that only looks at the observation vector.

    Among the moves that do not kill it, it prefers allowed moves, then moves after which eating the food is safe, then the shortest
    path to the food. Because it
    uses nothing but the observation, it also proves that the observation numbers contain what is needed
    to play well.
    """

    def act(self, obs) -> int:
        allowed = allowed_actions([obs])[0]
        best, best_key = int(Action.STRAIGHT), None
        for k in range(3):
            if obs[k] >= 0.5:
                continue
            key = (bool(allowed[k]), bool(obs[20 + k] >= 0.5), bool(obs[17 + k] >= 0.5),
                   bool(obs[14 + k] >= 0.5), -float(obs[11 + k]), float(obs[8 + k]))
            if best_key is None or key > best_key:
                best, best_key = k, key
        return best


def play_with_bot(env, seed: int, max_steps: int, bot=None) -> dict:
    """Plays one game with the bot; returns what happened."""
    bot = bot or ObservationBot()
    obs = env.reset(seed=seed)
    total, steps, info, terminated = 0.0, 0, {"score": 0}, False
    while steps < max_steps:
        obs, reward, terminated, truncated, info = env.step(bot.act(obs))
        total += reward
        steps += 1
        if terminated or truncated:
            break
    return {"steps": steps, "score": info["score"], "reward": total,
            "terminated": bool(terminated), "reason": info.get("reason", "")}


class LinearQAgent(QAgent):
    """A tiny numpy Q-learner (linear Q-function) so the training loop can be tested
    end to end without TensorFlow."""

    def __init__(self, spec: NetworkSpec = None, seed: int = 0):
        super().__init__(spec or NetworkSpec(SnakeEnv.OBS_SIZE, Action.count(), [8]))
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
