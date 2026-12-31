import random
from typing import List, Optional

from testing.episode_result import EpisodeResult
from learning.q_agent import QAgent
from game.env import RaceEnv
from game.env_config import EnvConfig


class Evaluator:
    """Plays many games with an agent and reports the results.

    All episodes advance in lock-step so the network is called once per step for the whole
    batch. Episode ``i`` always uses seed ``seed + i``: different weights therefore face the
    exact same levels, which makes the comparison fair.
    """

    def __init__(self, env_config: EnvConfig):
        self.env_config = env_config            # (start stage as given: 1 unless you say otherwise)

    def evaluate(self, agent: QAgent, episodes: int, seed: int, max_steps: int,
                 epsilon: float = 0.0) -> List[EpisodeResult]:
        envs = [RaceEnv(self.env_config, max_steps=max_steps, seed=seed + i)
                for i in range(episodes)]
        observations = [env.reset(seed=seed + i) for i, env in enumerate(envs)]
        returns = [0.0] * episodes
        results: List[Optional[EpisodeResult]] = [None] * episodes
        rng = random.Random(seed)
        active = list(range(episodes))
        while active:
            actions = agent.act([observations[i] for i in active], epsilon, rng)
            still_running = []
            for k, i in enumerate(active):
                obs, reward, terminated, truncated, info = envs[i].step(int(actions[k]))
                observations[i] = obs
                returns[i] += reward
                if terminated or truncated:
                    results[i] = EpisodeResult(seed + i, info["score"], envs[i].steps,
                                               returns[i], bool(info["game_over"]),
                                               bool(info["finished"]), int(info["stage"]))
                else:
                    still_running.append(i)
            active = still_running
        return results
