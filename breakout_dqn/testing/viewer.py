import random
import time
from typing import List

from game.env import BreakoutEnv
from game.env_config import EnvConfig
from game.render import Hud, Renderer, WindowClosed
from learning.q_agent import QAgent
from testing.episode_result import EpisodeResult


class AgentViewer:
    """Opens the game window and lets a trained agent play (needs pygame)."""

    def __init__(self, agent: QAgent, env_config: EnvConfig, scale: float = 1.0, fps: int = 60,
                 pause_seconds: float = 1.5):
        self.agent = agent
        self.env_config = env_config
        self.scale = scale
        self.fps = fps if fps > 0 else 60         # physics frames per second (60 = real time)
        self.pause_seconds = pause_seconds

    def run(self, episodes: int, seed: int, max_steps: int, epsilon: float = 0.0,
            say=print) -> List[EpisodeResult]:
        env = BreakoutEnv(self.env_config, max_steps=max_steps, seed=seed)
        renderer = Renderer(self.scale, caption="Pixel Breakout - agent")
        rng = random.Random(seed)
        hud = Hud()
        results: List[EpisodeResult] = []

        def on_frame(e: BreakoutEnv) -> None:             # called after every physics step
            if renderer.quit_requested():
                raise WindowClosed()
            hud.score = e.game.score
            renderer.draw(e.game, hud)
            renderer.tick(self.fps)

        try:
            for episode in range(episodes):
                obs = env.reset(seed=seed + episode)
                total, done, info = 0.0, False, {"score": 0, "bricks": 0, "walls": 0}
                while not done:
                    action = int(self.agent.act([obs], epsilon, rng)[0])
                    hud.info = f"episode {episode + 1}/{episodes}   step {env.steps}"
                    obs, reward, terminated, truncated, info = env.step(action, on_frame)
                    total += reward
                    done = terminated or truncated
                results.append(EpisodeResult(seed + episode, info["score"], env.steps, total,
                                             bool(terminated), int(info["bricks"]), int(info["walls"])))
                outcome = "out of lives" if terminated else "step limit"
                say(f"episode {episode + 1:>3}: score {info['score']:>5}  bricks {info['bricks']:>4}  "
                    f"walls {info['walls']:>2}  steps {env.steps:>5}  {outcome}")
                hud.title = "GAME OVER" if terminated else "TIME UP"
                hud.subtitle = f"score {info['score']}"
                renderer.draw(env.game, hud)
                time.sleep(self.pause_seconds)
                hud.title = ""
        except WindowClosed:
            say("window closed")
        finally:
            renderer.close()
        return results
