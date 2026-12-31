import random
import time
from typing import List

import pygame

from game.env import BackgammonEnv
from game.env_config import EnvConfig
from game.render import Hud, Renderer, WindowClosed
from learning.q_agent import QAgent
from testing.episode_result import EpisodeResult


class AgentViewer:
    """Opens the board and lets a trained agent play (needs pygame)."""

    def __init__(self, agent: QAgent, env_config: EnvConfig, scale: float = 1.0, fps: int = 2,
                 pause_seconds: float = 2.0):
        self.agent = agent
        self.env_config = env_config
        self.scale = scale
        self.fps = fps if fps > 0 else 2           # checker moves shown per second
        self.pause_seconds = pause_seconds

    def run(self, episodes: int, seed: int, max_steps: int, epsilon: float = 0.0,
            say=print) -> List[EpisodeResult]:
        env = BackgammonEnv(self.env_config, max_steps=max_steps, seed=seed)
        renderer = Renderer(self.scale, caption="Backgammon - agent")
        rng = random.Random(seed)
        hud = Hud()
        results: List[EpisodeResult] = []
        wins = losses = 0
        try:
            for episode in range(episodes):
                obs = env.reset(seed=seed + episode)
                total, done, info = 0.0, False, {"won": False, "gammon": 0, "borne_off": 0, "score": 0}
                while not done:
                    action = int(self.agent.act([obs], epsilon, rng)[0])
                    hud.info = f"game {episode + 1}/{episodes}   move {env.steps + 1}   dice {' '.join(map(str, env.rem)) or '-'}"
                    obs, reward, terminated, truncated, info = env.step(action)
                    total += reward
                    done = terminated or truncated
                    renderer.draw(env.pos, env.rem, hud)
                    renderer.tick(self.fps)
                    if any(event.type == pygame.QUIT for event in renderer.events()):
                        raise WindowClosed()
                results.append(EpisodeResult(seed + episode, int(info["score"]), env.steps, total,
                                             bool(terminated and not info["won"]), int(info["borne_off"]),
                                             int(info["gammon"])))
                wins += int(info["won"])
                losses += int(not info["won"] and terminated)
                outcome = ("win" if info["won"] else "loss") if terminated else "decision limit"
                say(f"game {episode + 1:>3}: {outcome:>14}  borne off {info['borne_off']:>2}  "
                    f"gammon {'yes' if info['gammon'] else 'no ':3}  decisions {env.steps:>4}")
                hud.wins, hud.losses = wins, losses
                hud.title = "YOU LOSE" if (terminated and not info["won"]) else ("AGENT WINS" if terminated else "TIME UP")
                hud.subtitle = "gammon!" if info["gammon"] else ""
                renderer.draw(env.pos, env.rem, hud)
                time.sleep(self.pause_seconds)
                hud.title, hud.subtitle = "", ""
        except WindowClosed:
            say("window closed")
        finally:
            renderer.close()
        return results
