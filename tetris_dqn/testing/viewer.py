import random
import time
from typing import List

from game.action import Action
from game.env import TetrisEnv
from game.env_config import EnvConfig
from game.render import Hud, Renderer, WindowClosed
from learning.q_agent import QAgent
from testing.episode_result import EpisodeResult


class AgentViewer:
    """Opens the game window and lets a trained agent play (needs pygame)."""

    def __init__(self, agent: QAgent, env_config: EnvConfig, scale: float = 1.0, fps: int = 8,
                 pause_seconds: float = 1.5):
        self.agent = agent
        self.env_config = env_config
        self.scale = scale
        self.fps = fps if fps > 0 else 8          # agent placements per second
        self.pause_seconds = pause_seconds

    def run(self, episodes: int, seed: int, max_steps: int, epsilon: float = 0.0,
            say=print) -> List[EpisodeResult]:
        self.agent.action_masking = self.env_config.action_mask
        env = TetrisEnv(self.env_config, max_steps=max_steps, seed=seed)
        renderer = Renderer(self.scale, caption="Pixel Tetris - DQN agent")
        rng = random.Random(seed)
        hud = Hud()
        results: List[EpisodeResult] = []
        try:
            for episode in range(episodes):
                obs = env.reset(seed=seed + episode)
                total, done, info = 0.0, False, {"score": 0, "points": 0, "pieces": 0}
                while not done:
                    if renderer.quit_requested():
                        raise WindowClosed()
                    action = int(self.agent.act([obs], epsilon, rng)[0])
                    rot, col = Action.decode(action)
                    hud.info = f"ep {episode + 1}/{episodes}  rot {rot} col {col}"
                    obs, reward, terminated, truncated, info = env.step(action)
                    total += reward
                    done = terminated or truncated
                    hud.score = info["points"]
                    renderer.draw(env.game, hud)
                    renderer.tick(self.fps)
                results.append(EpisodeResult(seed + episode, info["score"], env.steps, total,
                                             bool(terminated), int(info["points"])))
                outcome = "game over" if terminated else "step limit"
                say(f"episode {episode + 1:>3}: lines {info['score']:>5}  points {info['points']:>7}  "
                    f"pieces {env.steps:>5}  {outcome}")
                hud.title = "GAME OVER" if terminated else "PIECE LIMIT"
                hud.subtitle = f"{info['score']} lines"
                renderer.draw(env.game, hud)
                time.sleep(self.pause_seconds)
                hud.title = ""
        except WindowClosed:
            say("window closed")
        finally:
            renderer.close()
        return results
