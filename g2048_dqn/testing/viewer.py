import random
import time
from typing import List

from game.action import Action
from game.env import Game2048Env
from game.env_config import EnvConfig
from game.render import Hud, Renderer, WindowClosed
from learning.q_agent import QAgent
from testing.episode_result import EpisodeResult


class AgentViewer:
    """Opens the game window and lets a trained agent play (needs pygame)."""

    def __init__(self, agent: QAgent, env_config: EnvConfig, scale: float = 1.0, fps: int = 6,
                 pause_seconds: float = 1.5):
        self.agent = agent
        self.env_config = env_config
        self.scale = scale
        self.fps = fps if fps > 0 else 6          # agent moves per second
        self.pause_seconds = pause_seconds

    def run(self, episodes: int, seed: int, max_steps: int, epsilon: float = 0.0,
            say=print) -> List[EpisodeResult]:
        self.agent.action_masking = self.env_config.action_mask
        env = Game2048Env(self.env_config, max_steps=max_steps, seed=seed)
        renderer = Renderer(self.scale, caption="Pixel 2048 - DQN agent")
        rng = random.Random(seed)
        hud = Hud()
        results: List[EpisodeResult] = []
        try:
            for episode in range(episodes):
                obs = env.reset(seed=seed + episode)
                total, done, info = 0.0, False, {"score": 0, "max_tile": 0}
                while not done:
                    if renderer.quit_requested():
                        raise WindowClosed()
                    action = int(self.agent.act([obs], epsilon, rng)[0])
                    hud.info = f"ep {episode + 1}/{episodes}   {Action(action).name.lower()}"
                    obs, reward, terminated, truncated, info = env.step(action)
                    total += reward
                    done = terminated or truncated
                    hud.score = info["score"]
                    for _ in range(max(1, 60 // self.fps)):      # animate between two moves
                        renderer.draw(env.board, hud)
                        renderer.tick(60)
                results.append(EpisodeResult(seed + episode, info["score"], env.steps, total,
                                             bool(terminated), int(info["max_tile"])))
                outcome = "game over" if terminated else "step limit"
                say(f"episode {episode + 1:>3}: score {info['score']:>6}  max tile {info['max_tile']:>5}"
                    f"  moves {env.steps:>5}  {outcome}")
                hud.title = "GAME OVER" if terminated else "STEP LIMIT"
                hud.subtitle = f"biggest tile {info['max_tile']}"
                renderer.draw(env.board, hud)
                time.sleep(self.pause_seconds)
                hud.title = ""
        except WindowClosed:
            say("window closed")
        finally:
            renderer.close()
        return results
