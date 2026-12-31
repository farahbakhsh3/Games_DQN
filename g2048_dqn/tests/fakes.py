"""Helpers shared by the tests. Nothing here needs TensorFlow or pygame."""
import numpy as np

from game.action import Action
from game import settings as S
from game.board import Board
from game.env import Game2048Env
from learning.batch import Batch
from learning.learn_result import LearnResult
from learning.network_spec import NetworkSpec
from learning.q_agent import QAgent


class ObservationBot:
    """Scripted player that only looks at the observation vector: it decodes the board, tries
    each legal move on a copy and picks the one with the best simple score (merges, empty cells,
    big tiles kept in the bottom-left corner). Because it uses nothing but the 276 numbers, it
    also proves the observation holds everything needed to play."""

    def __init__(self, w_empty=2.0, w_merge=1.0, w_corner=1.5):
        self.w = (w_empty, w_merge, w_corner)

    @staticmethod
    def decode(obs):
        cells = np.asarray(obs[:S.SIZE * S.SIZE * S.LEVELS]).reshape(S.SIZE, S.SIZE, S.LEVELS)
        return tuple(tuple(int(v) for v in row) for row in cells.argmax(axis=2))

    def act(self, obs) -> int:
        rows = self.decode(obs)
        legal = [bool(x) for x in obs[S.SIZE * S.SIZE * S.LEVELS:][:4]]
        best, best_value = 0, -1e18
        for a in Action:
            if not legal[a]:
                continue
            new, _, exps = Board._apply(rows, a)
            empty = sum(v == 0 for r in new for v in r)
            corner = new[S.SIZE - 1][0] == max(max(r) for r in new)
            value = self.w[0] * empty + self.w[1] * exps + self.w[2] * 4 * corner
            if value > best_value:
                best, best_value = int(a), value
        return best


def play_with_bot(env, seed: int, max_steps: int, bot=None) -> dict:
    """Plays one game with the bot; returns what happened."""
    bot = bot or ObservationBot()
    obs = env.reset(seed=seed)
    total, steps, info = 0.0, 0, {"score": 0, "max_tile": 0, "moves": 0, "invalid": 0}
    terminated = False
    while steps < max_steps:
        obs, reward, terminated, truncated, info = env.step(bot.act(obs))
        total += reward
        steps += 1
        if terminated or truncated:
            break
    return {"steps": steps, "score": info["score"], "reward": total, "max_tile": info["max_tile"],
            "invalid": info["invalid"], "game_over": bool(terminated)}


class LinearQAgent(QAgent):
    """A tiny numpy Q-learner (linear Q-function) so the training loop can be tested
    end to end without TensorFlow."""

    def __init__(self, spec: NetworkSpec = None, seed: int = 0):
        super().__init__(spec or NetworkSpec(Game2048Env.OBS_SIZE, Action.count(), [8]))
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
