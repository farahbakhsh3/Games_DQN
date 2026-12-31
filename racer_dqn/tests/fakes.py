"""Helpers shared by the tests. Nothing here needs TensorFlow or pygame."""
import numpy as np

from game import settings as S
from game.action import Action
from game.env import RaceEnv
from learning.batch import Batch
from learning.learn_result import LearnResult
from learning.network_spec import NetworkSpec
from learning.q_agent import QAgent


class ObservationBot:
    """Scripted driver that only looks at the observation vector.

    It keeps to a lane, moves to a free neighbouring lane when the band ahead has a short
    time-to-collision, steers against the push of the bends and brakes when it must. Because it
    uses nothing but the 31 numbers, it also proves that the observation holds what is needed.
    """

    def __init__(self, **k):
        self.p = dict(kp=3.5, th=0.15, ttc_stay=4.5, ttc_ok=1.8, brake_ttc=1.3, ff=1.0)
        self.p.update(k)

    def act(self, obs) -> int:
        p = self.p
        v, x = obs[0] * S.MAX_SPEED, obs[1] * S.ROAD_HALF
        view = S.VIEW_RANGE * obs[7]
        spin = obs[3] > 0
        curv = obs[9] * S.CURVE_MAX
        dist = [obs[25 + k] * view for k in range(3)]
        ttc = [obs[28 + k] * 5.0 for k in range(3)]
        lane = max(0, min(S.LANES - 1, int(round(x / S.LANE_WIDTH + (S.LANES - 1) / 2.0))))
        target = (lane - (S.LANES - 1) / 2.0) * S.LANE_WIDTH
        choice = 1
        if ttc[1] < p["ttc_stay"] or dist[1] < 12:
            options = []
            for k in (0, 2):
                if 0 <= lane + (k - 1) < S.LANES:
                    options.append((ttc[k] if dist[k] > 8 else 0.0, k))
            options.sort(reverse=True)
            if options and options[0][0] > max(ttc[1], p["ttc_ok"]):
                choice = options[0][1]
                target = (lane + choice - 1 - (S.LANES - 1) / 2.0) * S.LANE_WIDTH
        auth = max(0.3, min(1.0, v / S.STEER_FULL_SPEED))
        u = ((target - x) * p["kp"] + p["ff"] * curv * v * S.DRIFT_LENGTH) / (S.LAT_SPEED * auth)
        steer = 1 if u > p["th"] else (-1 if u < -p["th"] else 0)
        pedal = 1
        if ttc[choice] < p["brake_ttc"] and dist[choice] < 40:
            pedal = -1
        elif ttc[choice] < p["ttc_ok"] and dist[choice] < 60:
            pedal = 0
        if spin:
            pedal = 0
        return int(Action.encode(steer, pedal))


def play_with_bot(env, seed: int, max_steps: int, bot=None) -> dict:
    """Plays one race with the bot; returns what happened."""
    bot = bot or ObservationBot()
    obs = env.reset(seed=seed)
    total, steps, info = 0.0, 0, {"score": 0, "stage": 1, "finished": False, "game_over": False,
                                  "crashes": 0}
    while steps < max_steps:
        obs, reward, terminated, truncated, info = env.step(bot.act(obs))
        total += reward
        steps += 1
        if terminated or truncated:
            break
    return {"steps": steps, "score": info["score"], "reward": total, "stage": info["stage"],
            "finished": info["finished"], "game_over": info["game_over"],
            "crashes": info["crashes"]}


class LinearQAgent(QAgent):
    """A tiny numpy Q-learner (linear Q-function) so the training loop can be tested
    end to end without TensorFlow."""

    def __init__(self, spec: NetworkSpec = None, seed: int = 0):
        super().__init__(spec or NetworkSpec(RaceEnv.OBS_SIZE, Action.count(), [8]))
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
