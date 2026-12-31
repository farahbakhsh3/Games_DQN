"""Helpers shared by the tests. Nothing here needs TensorFlow or pygame."""
import numpy as np

from game import settings as S
from game.action import Action
from game.env import TetrisEnv
from learning.batch import Batch
from learning.learn_result import LearnResult
from learning.network_spec import NetworkSpec
from learning.q_agent import QAgent


class ObservationBot:
    """Scripted player that only looks at the observation vector: among the legal placements
    it takes the one whose look-ahead numbers give the best classic heuristic (many lines,
    few holes, a flat low surface). Because it uses nothing but the 454 numbers, it also proves
    the observation holds everything needed to play well."""

    W_LINES, W_HOLES, W_BUMP, W_HEIGHT = 0.76, -0.36, -0.18, -0.51

    def act(self, obs) -> int:
        base = TetrisEnv.BOARD + 14
        legal = obs[base:base + S.ACTIONS] > 0.5
        feats = np.asarray(obs[base + S.ACTIONS:base + 6 * S.ACTIONS]).reshape(S.ACTIONS, 5)
        value = (self.W_LINES * feats[:, 0] * 4 + self.W_HOLES * feats[:, 1] * 20
                 + self.W_BUMP * feats[:, 2] * 40 + self.W_HEIGHT * feats[:, 4] * 100)
        value = np.where(legal, value, -1e9)
        return int(value.argmax())


def play_with_bot(env, seed: int, max_steps: int, bot=None) -> dict:
    """Plays one game with the bot; returns what happened."""
    bot = bot or ObservationBot()
    obs = env.reset(seed=seed)
    total, steps, info = 0.0, 0, {"score": 0, "points": 0, "pieces": 0, "invalid": 0}
    terminated = False
    while steps < max_steps:
        obs, reward, terminated, truncated, info = env.step(bot.act(obs))
        total += reward
        steps += 1
        if terminated or truncated:
            break
    return {"steps": steps, "lines": info["score"], "points": info["points"], "reward": total,
            "invalid": info["invalid"], "game_over": bool(terminated)}


class LinearQAgent(QAgent):
    """A tiny numpy Q-learner (linear Q-function) so the training loop can be tested
    end to end without TensorFlow."""

    def __init__(self, spec: NetworkSpec = None, seed: int = 0):
        super().__init__(spec or NetworkSpec(TetrisEnv.OBS_SIZE, Action.count(), [8]))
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
