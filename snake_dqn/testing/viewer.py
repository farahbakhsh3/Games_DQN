import random
import time
from typing import List

from game.action import Action
from game.env import SnakeEnv
from game.env_config import EnvConfig
from game.render import Hud, Renderer, WindowClosed
from learning.q_agent import QAgent
from testing.episode_result import EpisodeResult


class AgentViewer:
    """Opens the game window and lets a trained agent play (needs pygame)."""

    def __init__(self, agent: QAgent, env_config: EnvConfig, scale: int = 1, fps: int = 15,
                 pause_seconds: float = 0.8):
        self.agent = agent
        self.env_config = env_config
        self.scale = scale
        self.fps = fps if fps > 0 else 15          # agent decisions (moves) per second
        self.pause_seconds = pause_seconds

    def run(self, episodes: int, seed: int, max_steps: int, epsilon: float = 0.0,
            say=print) -> List[EpisodeResult]:
        self.agent.action_masking = self.env_config.action_mask
        env = SnakeEnv(self.env_config, max_steps=max_steps, seed=seed)
        renderer = Renderer(env.world.cols, env.world.rows, self.scale,
                            caption="Pixel Snake - DQN agent")
        rng = random.Random(seed)
        hud = Hud()
        results: List[EpisodeResult] = []
        try:
            for episode in range(episodes):
                obs = env.reset(seed=seed + episode)
                total, done, info = 0.0, False, {"score": 0}
                while not done:
                    if renderer.quit_requested():
                        raise WindowClosed()
                    action = int(self.agent.act([obs], epsilon, rng)[0])
                    hud.info = f"ep {episode + 1}/{episodes}   {Action(action).name.lower()}"
                    obs, reward, terminated, truncated, info = env.step(action)
                    total += reward
                    done = terminated or truncated
                    hud.score = info["score"]
                    renderer.draw(env.world, hud)
                    renderer.tick(self.fps)
                results.append(EpisodeResult(seed + episode, info["score"], env.steps, total,
                                             bool(terminated)))
                outcome = ("won" if info.get("won") else info.get("reason") or "time limit"
                           ) if terminated or truncated else ""
                say(f"episode {episode + 1:>3}: score {info['score']:>6}  steps {env.steps:>6}  "
                    f"{outcome}")
                hud.title = "BOARD FULL!" if info.get("won") else (
                    "GAME OVER" if terminated else "TIME LIMIT")
                renderer.draw(env.world, hud)
                time.sleep(self.pause_seconds)
                hud.title = ""
        except WindowClosed:
            say("window closed")
        finally:
            renderer.close()
        return results
