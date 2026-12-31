import random
import time
from typing import List

from game.action import Action
from game.env import FlappyEnv
from game.env_config import EnvConfig
from game.render import Hud, Renderer, WindowClosed
from learning.q_agent import QAgent
from testing.episode_result import EpisodeResult


class AgentViewer:
    """Opens the game window and lets a trained agent play (needs pygame)."""

    def __init__(self, agent: QAgent, env_config: EnvConfig, scale: int = 1, fps: int = 60,
                 pause_seconds: float = 0.8):
        self.agent = agent
        self.env_config = env_config
        self.scale = scale
        self.fps = fps if fps > 0 else 60
        self.pause_seconds = pause_seconds

    def run(self, episodes: int, seed: int, max_steps: int, epsilon: float = 0.0,
            say=print) -> List[EpisodeResult]:
        renderer = Renderer(self.scale, caption="Pixel Flap - DQN agent")
        env = FlappyEnv(self.env_config, max_steps=max_steps, seed=seed)
        rng = random.Random(seed)
        hud = Hud()
        results: List[EpisodeResult] = []

        def on_frame(e: FlappyEnv) -> None:
            if renderer.quit_requested():
                raise WindowClosed()
            hud.score = e.world.score
            renderer.draw(e.world, hud)
            renderer.tick(self.fps)

        try:
            for episode in range(episodes):
                obs = env.reset(seed=seed + episode)
                total, done, info = 0.0, False, {"score": 0}
                while not done:
                    action = int(self.agent.act([obs], epsilon, rng)[0])
                    hud.info = f"ep {episode + 1}/{episodes}   {Action(action).name.lower()}"
                    obs, reward, terminated, truncated, info = env.step(action, on_frame=on_frame)
                    total += reward
                    done = terminated or truncated
                results.append(EpisodeResult(seed + episode, info["score"], env.steps, total,
                                             bool(terminated)))
                say(f"episode {episode + 1:>3}: score {info['score']:>6}  steps {env.steps:>6}  "
                    f"{'crashed' if terminated else 'time limit'}")
                hud.title = "CRASHED" if terminated else "TIME LIMIT"
                renderer.draw(env.world, hud)
                time.sleep(self.pause_seconds)
                hud.title = ""
        except WindowClosed:
            say("window closed")
        finally:
            renderer.close()
        return results
